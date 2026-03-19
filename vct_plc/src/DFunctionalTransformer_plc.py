import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
import tensorflow_compression as tfc
import auxiliary_layers
import patcher
import math
from transformer_layers_swin import SwinTransformerBlock

_LATENT_NORM_FAC: float = 35.0
tfd = tfp.distributions

class GaussianMixtureEntropyModel(tf.Module):
    def __init__(self, minmax=64, name=None):
        super().__init__(name=name)
        self.minmax = minmax
        self.samples = tf.range(-minmax, minmax + 1, dtype=tf.float32)
        self.laplace = tfd.Laplace(loc=0., scale=1.)
        self.pmf_laplace = self.laplace.cdf(self.samples + 0.5) - self.laplace.cdf(self.samples - 0.5)

    def update_minmax(self, minmax):
        self.minmax = minmax
        self.samples = tf.range(-minmax, minmax + 1, dtype=tf.float32)
        self.pmf_laplace = self.laplace.cdf(self.samples + 0.5) - self.laplace.cdf(self.samples - 0.5)

    def get_likelihood(self, latent_hat, probs, means, scales):
        gaussian1 = tfd.Normal(loc=means[0], scale=scales[0])
        gaussian2 = tfd.Normal(loc=means[1], scale=scales[1])
        gaussian3 = tfd.Normal(loc=means[2], scale=scales[2])
        likelihoods_0 = gaussian1.cdf(latent_hat + 0.5) - gaussian1.cdf(latent_hat - 0.5)
        likelihoods_1 = gaussian2.cdf(latent_hat + 0.5) - gaussian2.cdf(latent_hat - 0.5)
        likelihoods_2 = gaussian3.cdf(latent_hat + 0.5) - gaussian3.cdf(latent_hat - 0.5)

        likelihoods = 0.999 * (probs[0] * likelihoods_0 + probs[1] * likelihoods_1 + probs[2] * likelihoods_2) \
                    + 0.001 * (self.laplace.cdf(latent_hat + 0.5) - self.laplace.cdf(latent_hat - 0.5))
        likelihoods = likelihoods + 1e-10
        return likelihoods

    def get_GMM_pmf(self, probs, means, scales):
        L = tf.shape(self.samples)[0]
        num_symbol = tf.shape(probs)[1]
        samples = tf.tile(tf.expand_dims(self.samples, 0), [num_symbol, 1])  # N, L
        scales = tf.tile(tf.expand_dims(scales, -1), [1, 1, L])
        means = tf.tile(tf.expand_dims(means, -1), [1, 1, L])
        probs = tf.tile(tf.expand_dims(probs, -1), [1, 1, L])
        likelihoods_0 = self._likelihood(samples, scales[0], means=means[0])
        likelihoods_1 = self._likelihood(samples, scales[1], means=means[1])
        likelihoods_2 = self._likelihood(samples, scales[2], means=means[2])
        pmf_clip = 0.999 * (probs[0] * likelihoods_0 + probs[1] * likelihoods_1 + probs[2] * likelihoods_2) \
                 + 0.001 * self.pmf_laplace
        return pmf_clip

    def _likelihood(self, inputs, scales, means=None):
        half = 0.5
        if means is not None:
            values = inputs - means
        else:
            values = inputs
        values = tf.abs(values)
        upper = self._standardized_cumulative((half - values) / scales)
        lower = self._standardized_cumulative((-half - values) / scales)
        likelihood = upper - lower
        return likelihood

    def _standardized_cumulative(self, inputs):
        half = 0.5
        const = -(2 ** -0.5)
        return half * tf.math.erfc(const * inputs)

    # 压缩/解压部分可根据实际需求用 numpy 或 tf.io 实现
    def compress(self, symbols, probs, means, scales):
        pmf_clip = self.get_GMM_pmf(probs, means, scales)
        # 这里省略熵编码实现
        return pmf_clip.numpy()  # 仅作示例

    def decompress(self, compressed, probs, means, scales):
        pmf = self.get_GMM_pmf(probs, means, scales).numpy()
        # 这里省略熵解码实现
        return tf.convert_to_tensor(np.argmax(pmf, axis=-1), dtype=tf.float32)  # 仅作示例

class DFunctionalTransformer(tf.Module):
    def __init__(self, latent_dim=192, dim=768, num_layers=6, num_heads=16, window_size=2,
                    mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., window_size_dec=4, window_size_enc=8,
                    drop_path=0., norm_layer = lambda: tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5), 
                    context_len=2, name='DFunctionalTransformer', packet_loss = 0):
        super().__init__(name=name)
        self.packet_loss = packet_loss
        self.dim = dim
        self.num_layers = num_layers
        self.window_size_dec = window_size_dec
        self.layers = []
        for i in range(num_layers):
            self.layers.append(
                SwinTransformerBlock(dim=dim,
                                     num_heads=num_heads,
                                     window_size=window_size,
                                     shift_size=0 if (i % 2 == 0) else window_size // 2, #第 0、2、4、6、8、10 层使用 不偏移窗口  第 1、3、5、7、9、11 层使用 窗口偏移（shifted window）
                                     mlp_ratio=mlp_ratio,
                                     qkv_bias=qkv_bias, qk_scale=qk_scale,
                                     drop=drop, attn_drop=attn_drop,
                                     drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                     norm_layer=norm_layer))
        self.delta = _LATENT_NORM_FAC
        self.embedding_layer = auxiliary_layers.make_embedding_layer(latent_dim, dim)
        self.post_embedding_norm = tf.keras.layers.LayerNormalization(
            axis=-1, epsilon=1e-5, name="after_embedding")
        self.dec_position = auxiliary_layers.LearnedPosition(
            "dec", window_size_dec**2, dim)
        # self.enc_position_joint = auxiliary_layers.LearnedPosition(
        #     "enc_joint", window_size_enc**2 * context_len, dim)
        self.patcher = patcher.Patcher(window_size_dec, "REFLECT")
        
        # self.entropy_parameters = tf.keras.Sequential([
        #     tf.keras.layers.Conv2D(filters=dim * 4, kernel_size=1, strides=1,padding='same', data_format='channels_first', input_shape=(dim, None, None)),
        #     tf.keras.layers.Activation('gelu'),
        #     tf.keras.layers.Conv2D(filters=dim * 4, kernel_size=1, strides=1, padding='same', data_format='channels_first'),
        #     tf.keras.layers.Activation('gelu'),
        #     tf.keras.layers.Conv2D(filters=latent_dim * 9, kernel_size=1, strides=1, padding='same', data_format='channels_first'),])

        self.prediction_head = tf.keras.Sequential([
            tf.keras.layers.Conv2D(filters=dim * 4, kernel_size=1, strides=1,padding='same', data_format='channels_first', input_shape=(dim, None, None)),
            tf.keras.layers.Activation('gelu'),
            tf.keras.layers.Conv2D(filters=dim * 4, kernel_size=1, strides=1, padding='same', data_format='channels_first'),
            tf.keras.layers.Activation('gelu'),
            tf.keras.layers.Conv2D(filters=latent_dim, kernel_size=1, strides=1, padding='same', data_format='channels_first'),])    

        # self.gmm_model = GaussianMixtureEntropyModel()
        # self.laplace = tfd.Laplace(loc=0, scale=1)     
        #self.mask_token = tf.Variable(tf.zeros((1, 1, latent_dim)), trainable=True, name="mask_token")   
        self.mask_token = tf.Variable(tf.zeros((1, latent_dim, 1, 1)), trainable=True, name="mask_token")

    def _embed_latent_q_patched(self, latent_q_patched): 
        latent_q_patched = latent_q_patched / _LATENT_NORM_FAC  #shepae = (b', seq_len, num_channels)
        latent_q_patched = self.embedding_layer(latent_q_patched)
        latent_q_patched = self.post_embedding_norm(latent_q_patched)
        return self.dec_position(latent_q_patched)
    
    def forward_with_given_mask(self, latent_q, encoded_patched, mask, h, w, training=None):
        B, C, H ,W = latent_q.shape  #(H, W) = (16, 16)
        x_masked = latent_q * mask + self.mask_token * (1 - mask)
        x_masked = tf.transpose(x_masked, [0, 2, 3, 1])  #(B, C, H, W) --> (B, H, W, C)
        x_masked_patched, (n_h, n_w) = self.patcher(x_masked, self.window_size_dec)
        x_masked_patched_emb = self._embed_latent_q_patched(x_masked_patched)
        tf.debugging.assert_shapes([
            (encoded_patched, ("B", "seq_len_enc", "d_model")),
            (x_masked_patched_emb, ("B", "seq_len_dec", "d_model")),])
        for _, layer in enumerate(self.layers):
            x_masked_patched_emb = layer(latent=x_masked_patched_emb, enc_output=encoded_patched, input_resolution=(4, 4), training=training)
        x_out = self.patcher.unpatch(x_masked_patched_emb, n_h, n_w, crop=(h, w))
        x_out = tf.transpose(x_out, [0, 3, 1, 2]) #(B, H, W, C) --> (B, C, H, W)
        # params = self.entropy_parameters(x_out) #(b,1728,16,16)
        # probs, means, scales = tf.split(params, 3, axis=1)
        # probs = tf.reshape(probs, [B, 3, C, H, W])
        # probs = tf.nn.softmax(probs, axis=1)
        # probs = tf.transpose(probs, perm=[1, 0, 2, 3, 4])
        # means = tf.reshape(means, [B, 3, C, H, W])
        # means = tf.transpose(means, perm=[1, 0, 2, 3, 4])
        # scales = tf.abs(scales)
        # scales = tf.reshape(scales, [B, 3, C, H, W])
        # scales = tf.transpose(scales, perm=[1, 0, 2, 3, 4])
        # scales = tf.clip_by_value(scales, 1e-10, 1e10)
        latent_pred = self.prediction_head(x_out)
        # return probs, means, scales, latent_pred
        return latent_pred

    def forward_with_random_mask(self, latent_unquantized, encoded_patched, masked_ratio=None, training=None):
        latent_unquantized = tf.transpose(latent_unquantized, [0, 3, 1, 2])  #(B, H, W, C) --> (B, C, H, W)
        B, C, H ,W = latent_unquantized.shape
        #encoded_patched = tf.concat(encoded_seqs, axis=-2)
        half = float(0.5)
        noise = tf.random.uniform(shape=tf.shape(latent_unquantized), minval=-half, maxval=half, dtype=latent_unquantized.dtype)
        latent_noise = latent_unquantized + noise
        latent_q = tfc.round_st(latent_unquantized)       

        def generate_random_mask(latent, r):
            shape = tf.shape(latent)
            B, C, H, W = shape[0], shape[1], shape[2], shape[3]
            # 生成 [H*W] 的标准正态分布
            mask_loc = tf.random.normal([H * W], dtype=latent.dtype)
            sorted_mask_loc = tf.sort(mask_loc, axis=0)
            threshold = sorted_mask_loc[r]
            mask = tf.where(mask_loc >= threshold, tf.ones_like(mask_loc), tf.zeros_like(mask_loc))
            # reshape 并扩展到 [B, C, H, W]
            mask = tf.reshape(mask, [1, 1, H, W])
            mask = tf.tile(mask, [B, C, 1, 1])
            return mask 
        if masked_ratio is not None:
            r = int(masked_ratio * H * W)
        else:
            r = math.floor(np.random.uniform(0.05, 0.99) * H * W)  # drop probability   生成要被mask的点数
        ratios = [p / 100 for p in range(80, 9, -10)]  # [0.7, 0.6, 0.5, ..., 0.1]
        r_list = [int(ratio * H * W) for ratio in ratios]
        r_test = int(self.packet_loss * H * W)
        mask = generate_random_mask(latent_q, r_test)
        #mask = generate_random_mask(latent_q, r_list[3])
        #packet_loss = np.mean(mask==0)
        packet_loss = tf.reduce_mean(tf.cast(mask == 0, tf.float32))
        #mask_params = mask.unsqueeze(0).repeat(3, 1, 1, 1, 1)  #(3, b', 192, 16, 16)
        mask_params = tf.tile(tf.expand_dims(mask, axis=0), [3, 1, 1, 1, 1]) #(3, b', 192, 16, 16)
        # probs, means, scales, latent_pred = self.forward_with_given_mask(latent_q, encoded_patched, mask, H, W, training=training) 
        latent_pred = self.forward_with_given_mask(latent_q, encoded_patched, mask, H, W, training=training)
        likelihoods_masked = tf.ones_like(latent_q)  #likelihoods_masked.shape =(b', 192, 16, 16)
        # likelihoods = self.gmm_model.get_likelihood(latent_noise[mask == 0],
        #                                             tf.reshape(probs[mask_params == 0], [3, -1]),
        #                                             tf.reshape(means[mask_params == 0], [3, -1]),
        #                                             tf.reshape(scales[mask_params == 0], [3, -1]))
        #likelihoods_masked = tf.where(mask == 0, likelihoods, likelihoods_masked)
        # flatten
        likelihoods_masked_flat = tf.reshape(likelihoods_masked, [-1])
        mask_flat = tf.reshape(mask, [-1])
        # 找到 mask==0 的位置
        mask_indices = tf.where(mask_flat == 0)[:, 0]  # shape [num_masked]
        # 用 tf.tensor_scatter_nd_update 替换
        # likelihoods_masked_flat = tf.tensor_scatter_nd_update(
        #     likelihoods_masked_flat,
        #     tf.expand_dims(mask_indices, 1),
        #     likelihoods
        # )
        # likelihoods_masked = tf.reshape(likelihoods_masked_flat, tf.shape(likelihoods_masked))  #shape: (8, 192, 16, 16)
        likelihoods_masked = 0
        latent_pred = latent_q * mask + latent_pred * (1 - mask)
        #print(latent_pred.shape)
        #print(likelihoods_masked.shape)
        return likelihoods_masked, latent_pred, packet_loss, mask  