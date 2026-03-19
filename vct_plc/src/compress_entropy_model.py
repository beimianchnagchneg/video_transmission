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

"""Core code of VCT: the temporal entropy model."""

from __future__ import annotations

from collections.abc import Sequence
import itertools
from typing import NamedTuple, Optional

from absl import logging
#from DFunctionalTransformer_plc import DFunctionalTransformer
import numpy as np
import tensorflow as tf
import tensorflow_compression as tfc

import auxiliary_layers
import bottlenecks
import metric_collection
import patcher
import new_patcher
import transformer_layers
import DFunctionalTransformer_plc
import TemporalGuideTransfomer


_LATENT_NORM_FAC: float = 35.0


def _unbatch(t, dims):
  """Reshapes first dimension, i.e. (b, ...) becomes (b', *dims, ...)."""
  b_in, *other_dims = t.shape
  b_out = b_in // np.prod(dims)
  return tf.reshape(t, (b_out, *dims, *other_dims))


class TemporalEntropyModelOut(NamedTuple):
  perturbed_latent: tf.Tensor
  original_bits: tf.tensor
  bits: tf.Tensor
  metrics: metric_collection.Metrics
  features: Optional[tf.Tensor] = None

class PreviousLatent(NamedTuple):
  quantized: tf.Tensor
  processed: tf.Tensor


class VCTEntropyModel(tf.Module):
  """Temporal Entropy model."""

  def __init__(
      self,
      num_channels,
      context_len = 2,
      window_size_enc = 4,
      window_size_dec = 4,
      num_layers_encoder_sep = 3,
      num_layers_encoder_joint = 2,
      num_layers_decoder = 5,
      d_model = 768,
      num_head = 16,
      mlp_expansion = 4,
      drop_out_enc = 0.0,
      drop_out_dec = 0.0,
      packet_loss_test = 0.0,
  ):
    if window_size_enc < window_size_dec:
      raise ValueError("Invalid config.")
    if num_channels < 0:
      raise ValueError("Invalid config.")
    super().__init__()
    self.num_channels = num_channels
    self.d_model = d_model
    self.bottleneck = bottlenecks.ConditionalLocScaleShiftBottleneck(
        round_indices=False, coding_rank=0)

    self.context_len = context_len
    self.encoder_sep = transformer_layers.EncoderSection(
        drop_out=drop_out_enc,
        num_layers=num_layers_encoder_sep,
        name="encoder_sep",
        d_model=d_model,
        num_head=num_head,
        mlp_expansion=mlp_expansion)
    self.encoder_joint = transformer_layers.EncoderSection(
        drop_out=drop_out_enc,
        num_layers=num_layers_encoder_joint,
        name="encoder_joint",
        d_model=d_model,
        num_head=num_head,
        mlp_expansion=mlp_expansion)

    #self.patcher = patcher.Patcher(window_size_dec, "REFLECT")
    self.patcher = new_patcher.TilePacketizer(window_size_dec, num_channels)
    self.learned_zero = auxiliary_layers.StartSym(num_channels)

    self.window_size_enc = window_size_enc
    self.window_size_dec = window_size_dec
    self.enc_position_sep = auxiliary_layers.LearnedPosition(
        "enc_sep", window_size_enc**2, d_model)
    self.enc_position_joint = auxiliary_layers.LearnedPosition(
        "enc_joint", window_size_enc**2 * context_len, d_model)
    self.dec_position = auxiliary_layers.LearnedPosition(
        "dec", window_size_dec**2, d_model)

    self.seq_len_dec = (window_size_dec ** 2)

    self.post_embedding_norm = tf.keras.layers.LayerNormalization(
        axis=-1, epsilon=1e-5, name="after_embedding")

    self.encoder_embedding = auxiliary_layers.make_embedding_layer(
        num_channels, d_model)
    self.decoder_embedding = auxiliary_layers.make_embedding_layer(
        num_channels, d_model)

    self.decoder = transformer_layers.Transformer(
        is_decoder=True,
        num_layers=num_layers_decoder,
        d_model=d_model,
        seq_len=self.seq_len_dec,
        num_head=num_head,
        mlp_expansion=mlp_expansion,
        drop_out=drop_out_dec,
    )

    self.packet_loss_predict = TemporalGuideTransfomer.TGMTRTransformer(
        latent_dim=num_channels, dim=d_model, num_layers=6, num_heads=num_head, window_size=(3, 8, 8), mlp_ratio=4., 
        qkv_bias=True, qk_scale=None, drop=drop_out_dec, attn_drop=drop_out_dec, window_size_dec=window_size_dec, 
        drop_path=0., norm_layer=tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name='Normalization'), 
        context_len=2, packet_loss=packet_loss_test)

    def _make_final(output_channels):
      return tf.keras.Sequential([
          tf.keras.layers.Dense(d_model),
          tf.keras.layers.LeakyReLU(),
          tf.keras.layers.Dense(d_model),
          tf.keras.layers.LeakyReLU(),
          tf.keras.layers.Dense(output_channels),
      ])

    self.mean = _make_final(num_channels)
    self.scale = _make_final(num_channels)

  def process_previous_latent_q(self, previous_latent_quantized,
                                training):
    # (b', seq_len, num_channels)
    latent_patches, _ = self.patcher.pack(previous_latent_quantized)
    patches = latent_patches / _LATENT_NORM_FAC

    # (b', seq_len, d_model)
    patches = self.encoder_embedding(patches)
    patches = self.post_embedding_norm(patches)
    patches = self.enc_position_sep(patches)
    patches = self.encoder_sep(patches, training)

    return PreviousLatent(previous_latent_quantized, processed=patches)

  def _embed_latent_q_patched(self, latent_q_patched):
    """Embeds current latent for decoder."""
    # (b', seq_len, num_channels)
    latent_q_patched = latent_q_patched / _LATENT_NORM_FAC
    # (b', seq_len, d_model)
    latent_q_patched = self.decoder_embedding(latent_q_patched)
    latent_q_patched = self.post_embedding_norm(latent_q_patched)
    return self.dec_position(latent_q_patched)

  def _get_transformer_output(
      self,
      *,
      encoded_patched,
      latent_q_patched,
      training,
      true_batch_size,
  ):
    """Calculates transformer distribution prediction."""
    if encoded_patched.shape[-1] != self.d_model:
      raise ValueError(f"Context must have final dim {self.d_model}, "
                       f"got shape={encoded_patched.shape}. "
                       "Did you run `process_previous_latent_q`?")

    latent_q_patched_shifted = self.learned_zero(latent_q_patched)
    latent_q_patched_emb_shifted = self._embed_latent_q_patched(
        latent_q_patched_shifted)
    del latent_q_patched  # Should not use after this line.

    tf.debugging.assert_shapes([
        (encoded_patched, ("B", "seq_len_enc", "d_model")),
        (latent_q_patched_emb_shifted, ("B", "seq_len_dec", "d_model")),
    ])

    # encoded_patched = self.enc_position_joint(encoded_patched)
    # encoded_patched = self.encoder_joint(encoded_patched, training)

    dec_output = self.decoder(
        latent=latent_q_patched_emb_shifted,
        enc_output=encoded_patched,
        training=training)

    mean = self.mean(dec_output)
    scale = self.scale(dec_output)

    return mean, scale, dec_output, metric_collection.Metrics.make()

  def _get_encoded_seqs(
      self,
      previous_latents
  ):
    encoded_seqs = [p.processed for p in previous_latents]
    if len(encoded_seqs) < self.context_len:
      if self.context_len == 2:
        return [encoded_seqs[0], encoded_seqs[0]]
      if self.context_len == 3:
        if len(encoded_seqs) == 1:
          return [encoded_seqs[0], encoded_seqs[0], encoded_seqs[0]]
        else:
          assert len(encoded_seqs) == 2  # Sanity.
          return [encoded_seqs[0], encoded_seqs[0], encoded_seqs[1]]
      raise ValueError(f"Unsupported: {self.context_len}")
    return encoded_seqs

  def __call__(
      self,
      latent_unquantized,
      previous_latents,
      training,
  ):
    """Does a forward pass through the entropy model.

    Args:
      latent_unquantized: Latent to transmit.
      previous_latents: Previous latents.
      training: Whether we are training.

    Returns:
      TemporalEntropyModelOut, see docstring there.
    """

    b, h, w, _ = latent_unquantized.shape
    encoded_seqs = self._get_encoded_seqs(previous_latents)
    b_enc, _, d_enc = encoded_seqs[0].shape
    if d_enc != self.d_model:
      raise ValueError(encoded_seqs[0].shape)

    latent_q = tfc.round_st(latent_unquantized)

    latent_q_patched, metadata = self.patcher.pack(latent_q)
    b_dec, _, d_dec = latent_q_patched.shape
    if d_dec != self.num_channels:
      raise ValueError(latent_q_patched.shape)
    if b_dec != b_enc:
      raise ValueError(
          f"Expected matching batch dimes, got {b_enc} != {b_dec}!")
    
    encoded_patched = tf.concat(encoded_seqs, axis=-2)
    encoded_patched = self.enc_position_joint(encoded_patched)
    encoded_patched = self.encoder_joint(encoded_patched, training)  #shape=(b*n_h*n_w, 128, 768)

    #train plc
    # likelihoods_masked, latent_pred, packet_loss, mask = self.packet_loss_predict.forward_with_random_mask(latent_unquantized=latent_unquantized,
    #                                                                                               encoded_patched=encoded_patched)
    # latent_pred = tf.transpose(latent_pred, [0, 2, 3, 1])  #(B,C,H,W)-->(B,H,W,C)
    mean, scale, dec_output, metrics = self._get_transformer_output(
        # Fuse all in the sequence dimension.
        #encoded_patched=tf.concat(encoded_seqs, axis=-2),
        encoded_patched=encoded_patched,
        latent_q_patched=latent_q_patched,
        training=training,
        true_batch_size=b)
    assert mean.shape == latent_q_patched.shape
    decoder_features = self.patcher.unpack(dec_output, metadata)

    # Each tensor here is (b', seq_len, num_channels).
    latent_unquantized_patched, _ = self.patcher.pack(latent_unquantized)
    output, bits = self.bottleneck(latent_unquantized_patched, mean, scale, training=training) # 量化加熵编码
    assert output.shape == bits.shape

    # (b, h, w, num_channels).
    output = self.patcher.unpack(output, metadata)
    assert output.shape == latent_unquantized.shape

    # (b, h, w, num_channels).
    # only used without TGMTR Module
    unpatched_bits = self.patcher.unpack(bits, metadata)
    mask = tf.zeros_like(unpatched_bits, dtype=tf.float32)
    masked_bits = unpatched_bits * mask

    if (training==True):
      bits_per_batch = tf.reduce_sum(unpatched_bits, axis=(1, 2, 3))
      original_bits_per_batch = bits_per_batch
    else:
      bits_per_batch = tf.reduce_sum(masked_bits, (1, 2, 3))
      original_bits_per_batch = tf.reduce_sum(unpatched_bits, (1, 2, 3))
    assert bits_per_batch.shape == [latent_unquantized.shape[0]]

    metrics.record_scalar("bits/total", tf.reduce_mean(bits_per_batch))
    metrics.record_scalar("mean_quantization_error", tf.reduce_mean(output - latent_unquantized))

    return TemporalEntropyModelOut(
        output,
        original_bits=original_bits_per_batch,
        bits=bits_per_batch,
        metrics=metrics,
        features=decoder_features)
