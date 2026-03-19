# coding=utf-8
# Copyright 2025 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Main model file."""
import os
import dataclasses
import functools
import itertools
import math
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence, Tuple, TypeVar

from absl import logging
import tensorflow as tf
from tensorflow_addons import optimizers as tfa_optimizers
from video_tensors import TrainingVideo, EvalVideo
from hyper import Hyperprior
import elic
import compress_entropy_model
import metric_collection
import schedule
import tf_memoize
import video_tensors
import tensorflow_compression as tfc


Metrics = metric_collection.Metrics
WithMetrics = metric_collection.WithMetrics
Tensor = tf.Tensor


def is_iframe(frame_index):
  return frame_index == 0


class Bottleneck(NamedTuple):
  """Bottleneck representing a single frame.."""

  latent_q: tf.Tensor
  original_bits: tf.Tensor
  bits: tf.Tensor  # (B,)
  entropy_model_features: Optional[tf.Tensor] = None
  # likelihoods: tf.Tensor
  # latent_pred: tf.Tensor


# Previous latents quantized, as well previous latents quantized and also
# processed by the entropy model.
State = Tuple[compress_entropy_model.PreviousLatent, Ellipsis]

# We can have None if the model does not produce reconstructions.
Image = tf.Tensor

# Hardcoded schedules, in ratios (of steps) or of base values.
HIGHER_LAMBDA_UNTIL = 0.15
HIGHER_LAMBDA_FACTOR = 10.0


class CompressionSchedule(schedule.KerasSchedule):
  """LR Schedule for compression, with a drop at the end and warmup."""

  def __init__(
      self,
      base_learning_rate,
      num_steps,
      warmup_until = 0.02,
      drop_after = 0.85,
      drop_factor = 0.1,
  ):
    super().__init__(
        base_value=base_learning_rate,
        warmup_steps=int(warmup_until * num_steps),
        vals=[1., drop_factor],
        boundaries=[int(drop_after * num_steps)])


LearningRateSchedule = tf.keras.optimizers.schedules.LearningRateSchedule


class _WrapAsWeightDecaySchedule(LearningRateSchedule):
  """Wraps a learning rate schedule into a weight decay schedule."""

  # This class is needed because we want to multiply the weight decay factor
  # for AdamW with the learning rate schedule. This only works for
  # tfa_optimizers.AdamW if we have a subclass of `LearningRateSchedule`.

  def __init__(self, lr_schedule, weight_decay):
    super().__init__()
    self._lr_schedule = lr_schedule
    self._weight_decay = weight_decay

  def __call__(self, step):
    return self._weight_decay * self._lr_schedule(step)


#Cls = Callable[Ellipsis, tf.Module]
Cls = Callable[..., tf.Module]


def build(cls, **kwargs):
  """Instantiates `cls` with `kwargs."""
  return cls(**kwargs)


@dataclasses.dataclass
class TransformConfig:
  """Configuration for {analysis,synthesis}_{image,glow,residual}.

  Attributes:
    num_channels: Number of channels in the latent space. Used through the arch.
    analysis_image: Transform to latent space from image space.
    synthesis_image: Transform from latent space to image space.
    vct_entropy_model_kwargs: Optional kwargs for VCTEntropyModel.
  """

  num_channels: int = 192

  analysis_image: Cls = functools.partial(
      elic.ElicAnalysis, channels=(128, 160, 192, 192))
  synthesis_image: Cls = functools.partial(
      elic.ElicSynthesis, channels=(192, 160, 128, 3))

  vct_entropy_model_kwargs: Mapping[str, Any] = dataclasses.field(
      default_factory=dict)

  @classmethod
  def light_transforms(cls):
    """Returns a light-weight config for testing."""
    return TransformConfig(
        num_channels=8,
        analysis_image=functools.partial(
            elic.ElicAnalysis, channels=(8, 8, 8, 8)),
        synthesis_image=functools.partial(
            elic.ElicSynthesis, channels=(8, 8, 8, 3)),
        vct_entropy_model_kwargs=dict(
            window_size_enc=4,
            window_size_dec=2,
            d_model=8,
            num_head=2,
            num_layers_encoder_sep=1,
            num_layers_decoder=2,
            mlp_expansion=2,
        ),
    )


class EncodeOut(NamedTuple):
  bottleneck: Bottleneck
  metrics: Metrics


class NetworkOut(NamedTuple):
  reconstruction: Image
  original_bits: tf.Tensor
  bits: tf.Tensor
  frame_metrics: Metrics

def _make_optimizer_and_lr_schedule(
    schedules_num_steps,
    weight_decay = 0.03,
    learning_rate = 1e-4,
    global_clipnorm = 1.0,
):
  """Returns optimizer and learning rate schedule."""

  lr_schedule = CompressionSchedule(
      base_learning_rate=learning_rate,
      num_steps=schedules_num_steps,
  )
  # lr_schedule = learning_rate 
  opt = tfa_optimizers.AdamW(
      learning_rate=lr_schedule,
      # NOTE: We only implement the weight-decay variant where the factor
      # multiplies the LR schedule.
      # Need an instance of LearningRateSchedule, hence the wrap!
      weight_decay=_WrapAsWeightDecaySchedule(lr_schedule, weight_decay),
      global_clipnorm=global_clipnorm,
      beta_1=0.9,
      beta_2=0.98,
      epsilon=1e-9,
  )
  return opt, lr_schedule


class ResidualBlock(tf.keras.layers.Layer):
  """Standard residual block."""

  def __init__(self, filters, kernel_size, activation = "relu"):
    super().__init__()
    self._conv_1 = tf.keras.layers.Conv2D(
        filters, kernel_size, padding="same")
    self._act_1 = tf.keras.layers.LeakyReLU()
    self._conv_2 = tf.keras.layers.Conv2D(
        filters, kernel_size, padding="same")
    self._act_2 = tf.keras.layers.LeakyReLU()

  def call(self, inputs):
    filtered_1 = self._act_1(self._conv_1(inputs))
    filtered_2 = self._act_2(self._conv_2(filtered_1))
    return filtered_2 + inputs


class Dequantizer(tf.keras.Model):
  """Implements dequantization.

  We feed y' = y + f(z) to the synthesis transform,
  where y is the latent and z is transformer/entropy model features.
  """
  def __init__(self,
               num_channels,
               d_model,
               name = "Dequantizer"):
    """Instantiates dequantizer."""
    super().__init__(name=name)
    self._d_model = d_model
    self._num_channels = num_channels
    with tf.name_scope("Dequantizer"):
      self._process = tf.keras.Sequential([
          tf.keras.layers.Dense(num_channels),
          tf.keras.layers.LeakyReLU(),
          ResidualBlock(num_channels, kernel_size=3, activation="lrelu"),
      ])
  #@tf.Module.with_name_scope
  def call(self, latent_q,
               entropy_features):
    """Calculates y'."""
    if entropy_features is None:
      b, h, w, _ = latent_q.shape
      entropy_features = tf.zeros((b, h, w, self._d_model), dtype=tf.float32)
    return latent_q + self._process(entropy_features)


class PerChannelWeight(tf.Module):
  """Learns a weight per channel and broadcasts these.

  This is used to get fake previous frames to encode the first frame.
  """

  def __init__(self,
               num_channels,
               name = None):
    super().__init__(name=name)
    self.weight = tf.Variable(
        tf.random.uniform((num_channels,)), trainable=True, name="weight")

  def __call__(self, latent_shape):
    assert latent_shape[-1] == self.weight.shape[0]
    return tf.ones(latent_shape, self.weight.dtype) * self.weight


def pad_tensor(
    tensor,
    target_factor,
    mode = "REFLECT"):
  """Pad `tensor` to be divisible by `target_factor`."""
  if target_factor <= 0:
    raise ValueError("target_factor must be positive (not %d)" % target_factor)
  if target_factor == 1:  # never need to pad in this case
    return tensor
  _, height, width, _ = tensor.shape
  height_padded = math.ceil(height / target_factor) * target_factor
  width_padded = math.ceil(width / target_factor) * target_factor
  return tf.pad(tensor, [[0, 0], [0, height_padded - height],
                         [0, width_padded - width], [0, 0]], mode)


# Represents tensors, tuple of tensors, dicts of tensors, etc.
_TensorStructure = TypeVar("_TensorStructure")


def _round_if_not_training(tensor, training):
  if not training:
    return tf.round(tensor)
  else:
    return tensor

def _mse_psnr_ssim(original, reconstruction, training):
  """Calculates mse, PSNR, and SSIM.

  If training is False, we quantize the pixel values before calculating the
  metrics.

  Args:
    original: Image, in [0, 1].
    reconstruction: Reconstruction, in [0, 1].
    training: Whether we are in training mode.

  Returns:
    Tuple mse, psnr, ssim.
  """
  # 1. 统一进行缩放和可选的量化(round)操作
  orig_scaled = _round_if_not_training(original * 255.0, training)
  recon_scaled = _round_if_not_training(reconstruction * 255.0, training)

  # 2. 计算 MSE
  mse_per_batch = tf.reduce_mean(
      tf.math.squared_difference(orig_scaled, recon_scaled),
      axis=(1, 2, 3)
  )
  mse = tf.reduce_mean(mse_per_batch)

  # 3. 计算 PSNR
  psnr_factor = -10. / tf.math.log(10.)
  psnr = tf.reduce_mean(psnr_factor * tf.math.log(mse_per_batch / (255.**2)))

  # 4. 计算 SSIM
  # tf.image.ssim 会返回 shape 为 [batch_size] 的一维张量
  # 因为我们传入的是缩放到了 [0, 255] 的图像，所以 max_val 设置为 255.0
  ssim_per_batch = tf.image.ssim(orig_scaled, recon_scaled, max_val=255.0)
  ssim = tf.reduce_mean(ssim_per_batch)

  return mse, psnr, ssim


def _iter_padded(
    tensor_structures,
    target_factor,
    mode = "REFLECT",
):
  """Pad each tensor structure such that it is divisible by `target_factor`."""
  pad = functools.partial(
      pad_tensor, target_factor=target_factor, mode=mode)
  for tensor_structure in tensor_structures:
    yield tf.nest.map_structure(pad, tensor_structure)


def _spy_spatial_shape(
    frames
):
  """Return (height, width) from the first frame, and also the full iterator."""
  it = iter(frames)
  head = next(it)
  spatial_shape = head.spatial_shape
  return spatial_shape, itertools.chain([head], it)


class Compress_Model(tf.Module):
  """Encapsulates model + loss + optimizer + metrics.

  Attributes:
    global_step: A (non-trainable) tf.Variable containing the global step.
  """

  def __init__(
      self,
      schedules_num_steps = 750_000,
      rd_lambda = 0.01,
      context_len = 2,
      range_code_transformer = False,
      lightweight = False,
      packet_loss_test = 0.0,
      current_stage = 1
  ):
    """Initializes the model.

    Args:
      schedules_num_steps: The total number of training steps (used for
        schedules).
      rd_lambda: The rate-distortion trade-off parameter (weighing the
        distortion).
      context_len: How many previous latents to feed.
      range_code_transformer: Use for eval to enable range coding (i.e.,
        calculatate bitrates using entropy coding)
      lightweight: If given, use lightweight transforms.
    """
    super().__init__()
    self.packet_loss_test = packet_loss_test
    self._step = 0
    self._all_trainable_variables = None
    self._did_jit_for_eval = False
    self._context_len = context_len
    self._schedules_num_steps = schedules_num_steps
    self._rd_lambda = rd_lambda
    self._pad_factor = 16
    self._optimizer, self._learning_rate_schedule = (
        _make_optimizer_and_lr_schedule(schedules_num_steps))
    if lightweight:
      self._transform_config = TransformConfig.light_transforms()
    else:
      self._transform_config = TransformConfig()
    self._range_code_transformer = range_code_transformer
    # 用于首帧的前两帧
    self._temporal_pad_token_maker = PerChannelWeight(
        num_channels=self._transform_config.num_channels)
    self._build_transforms(self._transform_config)
    self._hyperprior_model = Hyperprior(latent_channels=192, hyper_channels=192)
    self.current_stage  = current_stage

  def _build_transforms(self, config):
    logging.info("Building analysis_image=%s", config.analysis_image)
    logging.info("Building synthesis_image=%s", config.synthesis_image)
    logging.info("Building VCT with kargs=%s", config.vct_entropy_model_kwargs)

    self._analysis_image = build(config.analysis_image, output_channels=config.num_channels)
    self._synthesis_image = build(config.synthesis_image, output_channels=3)
    self._entropy_model_pframe = compress_entropy_model.VCTEntropyModel(
        num_channels=config.num_channels, **config.vct_entropy_model_kwargs, packet_loss_test=self.packet_loss_test)

    self._dequantizer = Dequantizer(config.num_channels,self._entropy_model_pframe.d_model)

  @property
  def global_step(self):
    """Returns the global step variable."""
    return self._optimizer.iterations

  def _scheduled_rd_lambda(self, index = None):
    """Returns the scheduled rd-lambda."""
    schedule_value = schedule.schedule_at_step(
        self.global_step,
        vals=[HIGHER_LAMBDA_FACTOR, 1.],
        boundaries=[int(self._schedules_num_steps * HIGHER_LAMBDA_UNTIL)],
    )
    return tf.convert_to_tensor(self._rd_lambda) * schedule_value

  def _encode_iframe_latent_with_pframe_model(self, latent, training):
    fake_previous_latent = self._temporal_pad_token_maker(latent.shape)
    assert fake_previous_latent.shape == latent.shape  # Programmer error.
    processed = (
        self._entropy_model_pframe.process_previous_latent_q(
            fake_previous_latent, training=training))
    return self._entropy_model_pframe(
        latent_unquantized=latent,
        previous_latents=(processed,),
        training=training)

  def _encode_iframe_latent(self, latent, training):
    """Encodes the I-frame latent."""
    return self._encode_iframe_latent_with_pframe_model(latent, training)

  def encode_iframe(self, frame, training, cache):
    latent = self._analysis_image(frame.rgb, training=training)
    output = self._encode_iframe_latent(latent, training)  
    metrics = output.metrics
    #print(f"bpp: {output.bits}, likelihoods: {output.likelihoods.shape}")
    bottleneck = Bottleneck(output.perturbed_latent, output.original_bits, output.bits, output.features)
    #print(f"bpp: {bottleneck.bits}, likelihoods: {bottleneck.likelihoods.shape}")
    decode_iframe = tf_memoize.bind(self.decode_iframe, cache)
    _, state, _ = decode_iframe(bottleneck, training)
    return state, EncodeOut(bottleneck, metrics)

  @tf_memoize.memoize
  def decode_iframe(self, bottleneck, training):
    metrics = Metrics.make()
    latent_q = bottleneck.latent_q  #shape: (8, 16, 16, 192)
    #print(f"latent_q: {latent_q.shape}, latent_pred: {latent_pred.shape}")
    synthesis_in = self._dequantizer(
        latent_q=latent_q, entropy_features=bottleneck.entropy_model_features)
    reconstruction = self._synthesis_image(synthesis_in, training=training)
    latent_q = bottleneck.latent_q
    # TODO(mentzer): Remove.
    latent_q = tf.stop_gradient(latent_q)
    previous_latent = self._entropy_model_pframe.process_previous_latent_q(
        latent_q, training=training)
    # Note that this is a tuple, we start with a 1-length context.
    state: State = (previous_latent,)
    return reconstruction, state, metrics

  def encode_pframe(self, frame, frame_index, state, training, cache):
    metrics = Metrics.make()
    latent = self._analysis_image(frame.rgb, training=training)

    if not training and self._range_code_transformer:
      # Note that at the moment, we also decode right away inside
      # `range_code`. This means this is slower than it should be.
      output = self._entropy_model_pframe.range_code(
          latent_unquantized=latent,
          previous_latents=state,
          run_decode=frame_index < 5)
    else:
      output = self._entropy_model_pframe(  #VCT
          latent_unquantized=latent,
          previous_latents=state,
          training=training)

    assert output.features is not None
    bottleneck = Bottleneck(output.perturbed_latent, output.original_bits, output.bits, output.features)
    metrics.merge(output.metrics)

    decode_pframe = tf_memoize.bind(self.decode_pframe, cache)
    _, new_state, _ = decode_pframe(bottleneck, frame_index, state, training, cache)

    return new_state, EncodeOut(bottleneck, metrics)

  @tf_memoize.memoize
  def decode_pframe(self, bottleneck, frame_index, state, training, cache):
    latent_q = bottleneck.latent_q
    synthesis_in = self._dequantizer(latent_q=latent_q,entropy_features=bottleneck.entropy_model_features)
    reconstruction = self._synthesis_image(synthesis_in, training=training)
    # Preprocess `latent_q`.
    next_state_entry = self._entropy_model_pframe.process_previous_latent_q(
        latent_q, training=training)
    new_state = (*state, next_state_entry)
    new_state = new_state[0-self._context_len:]
    return reconstruction, new_state, metric_collection.Metrics.make()

  def encode_frames(self, frames, training, cache):
    state = None
    for frame_index, frame in enumerate(frames):
      if is_iframe(frame_index):
        state, encode_out = self.encode_iframe(frame, training, cache)
      else:
        assert state is not None
        state, encode_out = self.encode_pframe(frame, frame_index, state, training, cache)
      yield encode_out

  def decode_frames(self, bottlenecks, training, cache):
    decode_iframe = tf_memoize.bind(self.decode_iframe, cache)
    decode_pframe = tf_memoize.bind(self.decode_pframe, cache)

    state = None
    for frame_index, bottleneck in enumerate(bottlenecks):
      if is_iframe(frame_index):
        reconstruction, state, frame_metrics = decode_iframe(
            bottleneck, training)
      else:
        assert state is not None
        reconstruction, state, frame_metrics = decode_pframe(
            bottleneck, frame_index, state, training, cache)
      yield reconstruction, frame_metrics

  def encode_and_decode_frames(self, frames, training, cache):
    """Encodes and decodes frames, and also handles padding/unpadding."""

    (height, width), frames = _spy_spatial_shape(frames)
    frames = _iter_padded(frames, self._pad_factor)

    encode_outs = self.encode_frames(frames, training, cache)

    # Jointly iterate over `encode_outs` twice.
    encode_outs, encode_outs_tee = itertools.tee(encode_outs)
    reconstructions_with_metrics = self.decode_frames(
        (encode_out.bottleneck for encode_out in encode_outs_tee),
        training, cache)

    for ((reconstruction, decode_metrics), encode_out) in zip(
        reconstructions_with_metrics, encode_outs):
      frame_metrics = Metrics.make()
      frame_metrics.merge(encode_out.metrics)
      frame_metrics.merge(decode_metrics)
      reconstruction = reconstruction[:, :height, :width, :]
      yield NetworkOut(
          reconstruction=reconstruction,
          original_bits=encode_out.bottleneck.original_bits,
          bits=encode_out.bottleneck.bits,
          frame_metrics=frame_metrics
      )

  def frame_loss(self, frame, network_out, training):
    b, height, width, _ = frame.rgb.shape
    num_pixels = height * width
    #num_pixels_1 = num_pixels * b
    bpp_loss = tf.reduce_mean(network_out.bits / num_pixels)
    original_bpp = tf.reduce_mean(network_out.original_bits / num_pixels)
    #print(f"likelihoods: {network_out.likelihoods}{network_out.likelihoods.shape}")
    tf.debugging.check_numerics(bpp_loss, "bpp_loss")

    metrics = Metrics.make()

    mse, psnr, ssim = _mse_psnr_ssim(frame.rgb, network_out.reconstruction, training)
    distortion_loss = mse
    rd_loss = bpp_loss + (self._scheduled_rd_lambda() * distortion_loss)
    # rd_loss = bpp_loss + (tf.convert_to_tensor(0.01 * (2 ** 0), dtype=tf.float32) * distortion_loss)
    metrics.record_image("reconstruction", network_out.reconstruction)
    metrics.record_scalar("mse", mse)
    metrics.record_scalar("psnr", psnr)
    metrics.record_scalar("ssim", ssim)

    # Check for NaNs in the loss
    tf.debugging.check_numerics(rd_loss, "rd_loss")

    metrics.record_scalar("rd_loss", rd_loss)
    metrics.record_scalar("bpp", tf.reduce_mean(network_out.bits / num_pixels))
    metrics.record_scalar("original_bpp", tf.reduce_mean(network_out.original_bits / num_pixels))
 
    return rd_loss, metrics, distortion_loss, bpp_loss, original_bpp

  def video_loss(self, video, training, cache):
    """Compute rd loss over a video batch, as well as metrics."""
    video.validate_shape()
    frames = video.get_frames()
    network_outs = self.encode_and_decode_frames(frames, training, cache)

    rd_losses = []
    distortion_losses = []
    bpp_losses = []
    frame_metrics_list = []
    metrics = Metrics.make()
    
    for frame_index, (frame, network_out) in enumerate(zip(frames, network_outs)):
        rd_loss, rd_metrics, distortion_loss, bpp_loss, _ = self.frame_loss(
            frame,
            network_out,
            training=training,
        )
        # P帧赋予 10倍 的 R-D 权重
        if is_iframe(frame_index):
            rd_loss_weight = 1.0
        else:
            rd_loss_weight = 10.0
            
        rd_loss_scaled = rd_loss * rd_loss_weight
        rd_losses.append(rd_loss_scaled)
        
        distortion_loss_scaled = distortion_loss * rd_loss_weight
        distortion_losses.append(distortion_loss_scaled)
        
        bpp_loss_scaled = bpp_loss * rd_loss_weight
        bpp_losses.append(bpp_loss_scaled)

        frame_metrics = network_out.frame_metrics
        frame_metrics.merge(rd_metrics)
        frame_metrics.record_scalar("rd_loss_weight", rd_loss_weight)
        frame_metrics.record_scalar("rd_loss_scaled", rd_loss_scaled)
        frame_metrics.record_scalar("bpp_loss_scaled", bpp_loss_scaled)
        frame_metrics_list.append(frame_metrics)
        metrics.merge(f"frame_{frame_index}", frame_metrics)

    # 计算序列平均 Loss
    video_rd_loss = tf.reduce_mean(rd_losses)
    video_d_loss = tf.reduce_mean(distortion_losses)
    video_bpp_loss = tf.reduce_mean(bpp_losses)

    # 统一打包进 metrics 供 TensorBoard 记录
    metrics.record_scalar("video_rd_loss", video_rd_loss)
    metrics.record_scalar("video_loss", video_rd_loss) 
    metrics.record_scalar("video_d_loss", video_d_loss) # 补充记录 d_loss
    metrics.record_scalar("video_bpp_loss", video_bpp_loss)
    metrics.record_scalar("num_frames", video.num_frames)

    metrics.record_scalar("scheduled_rd_lambda", self._scheduled_rd_lambda())
    metrics.record_scalar("scheduled_learning_rate", self._learning_rate_schedule(self.global_step))
    
    avg_metrics = Metrics.reduce(frame_metrics_list, scalar_reduce_fn=tf.reduce_mean)
    metrics.merge("video_avg", avg_metrics)
    
    # 仅返回反向传播必需的计算图节点 (video_rd_loss) 和日志字典 (metrics)
    return video_rd_loss, metrics

  def _assert_cache_hits(self, num_frames, cache):
    num_iframes = sum(is_iframe(i) for i in range(num_frames))
    num_pframes = num_frames - num_iframes
    def assert_hits(info, expected, actual):
      if expected != actual:
        raise AssertionError(
            f"Expected {expected} hits for {info}, got {actual}!")
    # pytype: disable=attribute-error
    assert_hits("decode_iframe",
                num_iframes, self.decode_iframe.get_total_cache_hits(cache))
    assert_hits("decode_pframe",
                num_pframes, self.decode_pframe.get_total_cache_hits(cache))
    # pytype: enable=attribute-error

  def load_ckpt_compress(self, path, stage_to_load, specific_ckpt=None):
    """
    统一的 Checkpoint 加载函数，支持训练与推理。
    Args:
        path: checkpoint 的根目录 (与 write_ckpt_compress 里的 path 一致)
        stage_to_load: 要加载的权重阶段 (1, 2 或 3)
        specific_ckpt: (可选) 指定加载某个特定的权重文件，比如 "ckpt-750000"。
                        如果不传，则自动加载该 stage 目录下的最新权重。
    """
    # 1. 确定要加载的子目录
    load_dir = os.path.join(path, f"stage_{stage_to_load}")
    # 2. 确定具体的 checkpoint 文件路径
    if specific_ckpt:
        ckpt_path = os.path.join(load_dir, specific_ckpt)
    else:
        ckpt_path = tf.train.latest_checkpoint(load_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"[Checkpoint Load] ❌ 未在 {load_dir} 找到可用的权重！")
    # 3. 动态构建加载字典 (这里的 Key 必须和保存时一模一样！)
    checkpoint_items = {} 
    if stage_to_load == 1:
        checkpoint_items.update({
            "analysis_model": self._analysis_image,
            "synthesis_model": self._synthesis_image,
            "hyperprior_model": self._hyperprior_model
        })
    elif stage_to_load == 2:
        checkpoint_items.update({
            "pad_token_maker": self._temporal_pad_token_maker,
            "entropy_model": self._entropy_model_pframe,
            "dequantizer": self._dequantizer
        })
    elif stage_to_load == 3:
        checkpoint_items.update({
            "analysis_model": self._analysis_image,
            "synthesis_model": self._synthesis_image,
            "pad_token_maker": self._temporal_pad_token_maker,
            "entropy_model": self._entropy_model_pframe,
            "dequantizer": self._dequantizer
        })
    else:
        raise ValueError(f"未知的 stage_to_load: {stage_to_load}")
    # 4. 构造加载器并执行加载
    ckpt_loader = tf.train.Checkpoint(**checkpoint_items)
    # expect_partial() 极其关键：它允许你只加载权重文件中存在的部分，忽略多余的。
    ckpt_loader.restore(ckpt_path).expect_partial()
    print(f"[Checkpoint Load] ✅ 成功加载 Stage {stage_to_load} 权重:")
    print(f"  → 来源: {ckpt_path}")
  
  def write_ckpt_compress(self, path, step, stage):
    """保存压缩模块的 TF checkpoint 到指定目录"""
    # 修复 1：为每个 stage 创建一个固定的子目录，确保 max_to_keep 生效
    save_dir = os.path.join(path, f"stage_{stage}")
    os.makedirs(save_dir, exist_ok=True)
    # 修复 2：根据 stage，动态打包需要保存的【完整模型对象】，而不是变量列表
    checkpoint_items = {}
    if stage == 1:
        checkpoint_items.update({
            "analysis_model": self._analysis_image,
            "synthesis_model": self._synthesis_image,
            "hyperprior_model": self._hyperprior_model
        })
    elif stage == 2:
        checkpoint_items.update({
            "pad_token_maker": self._temporal_pad_token_maker,
            "entropy_model": self._entropy_model_pframe,
            "dequantizer": self._dequantizer
        })
    elif stage == 3:
        checkpoint_items.update({
            "analysis_model": self._analysis_image,
            "synthesis_model": self._synthesis_image,
            "pad_token_maker": self._temporal_pad_token_maker,
            "entropy_model": self._entropy_model_pframe,
            "dequantizer": self._dequantizer
        })
    # 构造 checkpoint 对象 (** 解包字典，传入 kwargs)
    ckpt_compress = tf.train.Checkpoint(**checkpoint_items)
    # 修复 3：Manager 绑定固定的 save_dir
    manager_compress = tf.train.CheckpointManager(
        ckpt_compress, 
        directory=save_dir, 
        max_to_keep=3
    )
    # 修复 4：直接获取 save 返回的真实路径，避免查错文件夹
    saved_path = manager_compress.save(checkpoint_number=step)
    return {"compress": saved_path}
  
  def train_step(self, video):
    """Run a training step and return metrics."""
    cache = tf_memoize.create_cache()
    # 建议在外部循环控制这个变量，比如存在 self.current_stage 中
    stage = self.current_stage 
    # 【核心优化】：去掉了 persistent=True！
    # 以前因为要算两次梯度（主网络一次，PLC一次），必须保持 tape 存活。
    # 现在只算一次梯度，去掉它可以让 TensorFlow 在算完后立刻释放海量显存！
    with tf.GradientTape() as tape:
      if stage >= 2:
          # 注意：你需要同步把你写的 `video_loss` 函数里的 plc 返回值也删掉
          # 这里我假设它现在只返回总 loss 和 metrics
          video_loss, metrics = self.video_loss(video, training=True, cache=cache)
          # 分布式策略下的 Loss 缩放
          local_loss = video_loss / tf.distribute.get_strategy().num_replicas_in_sync
      else:
          # Stage 1: 调用我们之前修好的单帧预训练 Loss
          frame_loss, metrics, r = self.decoder_encoder_loss(video, training=True)
          local_loss = frame_loss / tf.distribute.get_strategy().num_replicas_in_sync       
    # 1. 精准获取当前 stage 需要更新的参数 (调用上一轮我们写好的函数)
    var_list = self.get_trainable_variables_compress(stage)
    # 2. 计算梯度
    gradients = tape.gradient(local_loss, var_list)
    # 3. 更新主参数
    self._optimizer.apply_gradients(zip(gradients, var_list))
    return metrics
  
  def get_trainable_variables_compress(self, stage):
    def ensure_nonempty(seq):
      # 强制转换为 list，防止后续列表拼接时类型报错 (比如 Tuple + List)
      seq_list = list(seq)
      if not seq_list:
        raise ValueError("No trainable variables!")
      return seq_list      
    analysis_vars = ensure_nonempty(self._analysis_image.trainable_variables)
    synthesis_vars = ensure_nonempty(self._synthesis_image.trainable_variables)
    if stage == 1:
      # 【核心修复】必须把超先验网络的参数加进来一起训！
      hyperprior_vars = ensure_nonempty(self._hyperprior_model.trainable_variables)
      return analysis_vars + synthesis_vars + hyperprior_vars   
    pad_token_vars = ensure_nonempty(self._temporal_pad_token_maker.trainable_variables) 
    # 优化：直接转成 list，不需要写 for 循环 append
    entropy_vars = ensure_nonempty(self._entropy_model_pframe.trainable_variables)
    dequantizer_vars = ensure_nonempty(self._dequantizer.trainable_variables)   
    if stage == 2:
      # Stage 2：冻结 E 和 D，只训熵模型相关组件
      compress_vars = pad_token_vars + entropy_vars + dequantizer_vars
      return compress_vars
    elif stage == 3:
      # Stage 3：联合微调 (注意：这里不需要 hyperprior_vars，因为它在 Stage 1 后就被抛弃了)
      compress_vars = analysis_vars + synthesis_vars + pad_token_vars + entropy_vars + dequantizer_vars
      return compress_vars

  def _prepare_for_evaluate(self):
    if not self._did_jit_for_eval:
      if self._range_code_transformer:
        self._entropy_model_pframe.prepare_for_range_coding()

      logging.info("Will jit `entropy_model_pframe`...")
      self._entropy_model_pframe.__call__ = tf.function(jit_compile=True)(
          self._entropy_model_pframe.__call__)
      self._entropy_model_pframe.process_previous_latent_q = tf.function(
          jit_compile=True)(
              self._entropy_model_pframe.process_previous_latent_q)
      self._did_jit_for_eval = True
      logging.info("Did jit `entropy_model_pframe`.")

  def evaluate(self, video):
    """Runs evaluation on a single video.
    NOTE: If `gop_size` is configured for continuous eval or flume eval,
    `video` will actually be a single gop, not the entire video.
    Args:
      video: A video to evaluate
    Yields:
      Eval metrics for each frame.
    """
    self._prepare_for_evaluate()
    frames = video.get_frames()
    network_outs = self.encode_and_decode_frames(
        frames, training=False,
        cache=None)  # No memoize cache for eval.
    results = []
    for i, (frame, network_out) in enumerate(zip(frames, network_outs)):
      logging.info("Compressing frame %d", i)
      _, rd_metrics, _, _, _ = self.frame_loss(frame, network_out, training=False)
      network_out.frame_metrics.merge(rd_metrics)
      is_last_frame = (i == len(frames) - 1)
      if is_last_frame:
        network_out.frame_metrics.merge("last_frame", rd_metrics)
      #yield network_out.frame_metrics
      results.append(network_out.frame_metrics)
    return results

  def decoder_encoder_loss(self, frame, training):
    """Compute rd loss over a video batch, as well as metrics."""
    # 【注意】如果是刚开始训练，建议把 beta 设为 0.1 或更高，等画面清晰后再降回 0.01
    beta = tf.convert_to_tensor(0.01, dtype=tf.float32)
    frame.validate_shape()
    frames = frame.get_frames()
    frames_raw = frames[0]
    (height, width), frames = _spy_spatial_shape(frames)
    frame_padded = next(_iter_padded(frames, self._pad_factor))
    # 1. 编码器提取潜变量
    latent = self._analysis_image(frame_padded.rgb, training=training)
    # 【核心防御 3】确保 latent 是 4D [B, H, W, C]，TFC 严禁输入 3D 张量
    if len(latent.shape) == 3:
        latent = tf.expand_dims(latent, 0)
    # 2. 经过正确的超先验网络
    latent_q, y_likelihoods, z_likelihoods = self._hyperprior_model(latent, training=training)
    # 3. 计算真实的码率 R (转化为 bpp: bits per pixel)
    num_pixels = tf.cast(tf.reduce_prod(tf.shape(frame_padded.rgb)[1:3]), tf.float32)
    # 【核心防御 4】加 1e-9 防止 -log(0) 导致 NaN
    rate_y = tf.reduce_sum(-tf.math.log(y_likelihoods + 1e-9) / tf.math.log(2.0)) / num_pixels
    rate_z = tf.reduce_sum(-tf.math.log(z_likelihoods + 1e-9) / tf.math.log(2.0)) / num_pixels
    # 将 y 和 z 的开销加起来，才是完整的码率
    r = rate_y + rate_z
    # 4. 解码重建
    reconstruction = self._synthesis_image(latent_q, training=training)
    reconstruction = reconstruction[:, :height, :width, :]
    # 确保 target_image 也是 4D，以对齐 MSE 计算
    target_image = frames_raw.rgb
    if len(target_image.shape) == 3:
        target_image = tf.expand_dims(target_image, 0)
    # 5. 计算失真 D (MSE 和 PSNR)
    mse, psnr, ssim = _mse_psnr_ssim(target_image, reconstruction, training)
    # 6. 总率失真 Loss 闭环
    rate_distortion_loss = r + beta * mse
    # 记录所有关键指标
    metrics_stage_1 = Metrics.make()
    metrics_stage_1.record_image("reconstruction", reconstruction)
    metrics_stage_1.record_scalar("mse", mse)
    metrics_stage_1.record_scalar("psnr", psnr)
    metrics_stage_1.record_scalar("ssim", ssim)
    metrics_stage_1.record_scalar("rd_loss", rate_distortion_loss)
    metrics_stage_1.record_scalar("bpp", r)  # 强烈建议记录码率，方便监控是否过拟合

    return rate_distortion_loss, metrics_stage_1, r
  
  def evalute_stage_1(self, video):
    """Evaluate stage 1, which is analysis_image and synthesis_image."""
    _, test_metrics, _ = self.decoder_encoder_loss(video, training=False)
    return test_metrics
    
  def initialize_stage_1_variables(self):
    """触发 analysis_image, hyperprior_model 和 synthesis_image 的变量初始化"""
    print("[Init] Initializing stage 1 variables...")
    # dummy_input: [Batch, H, W, C]
    dummy_input = tf.random.uniform(shape=(8, 256, 256, 3), dtype=tf.float32) 
    # 1. 初始化 GA
    latent = self._analysis_image(dummy_input, training=True)
    # 2. 【核心修复】必须初始化超先验模型！取代 tfc.round_st
    latent_q, _, _ = self._hyperprior_model(latent, training=True)
    # 3. 初始化 GS
    _ = self._synthesis_image(latent_q, training=True)
    print("[Init] Stage 1 variables initialized.")

  def initialize_video_pipeline(self):
    """触发 entropy_model_pframe 和 dequantizer 等 Stage 2和3 组件的变量初始化"""
    print("[Init] Initialize_video_pipeline variables...")
    cache = tf_memoize.create_cache()
    # 构造 Dummy Video: [Batch, Frames, H, W, C]
    dummy_input = tf.random.uniform(shape=(3, 3, 256, 256, 3), minval=0, maxval=256, dtype=tf.float32)
    dummy_input = tf.cast(dummy_input, tf.uint8)
    video = TrainingVideo.make(tf.convert_to_tensor(dummy_input, dtype=tf.uint8))
    _ = self.video_loss(video, training=True, cache=cache)
    print("[Init] Video pipeline variables initialized.")



