import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
import tensorflow_compression as tfc
import auxiliary_layers
import patcher
import math
from transformer_layers_3D_swin import VideoSwinTransformerBlock

_LATENT_NORM_FAC: float = 35.0
tfd = tfp.distributions

class TGMTRTransformer(tf.Module):
    def __init__(self, latent_dim=192, dim=768, num_layers=6, num_heads=16, window_size=(3, 8, 8),
                    mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., window_size_dec=4, window_size_enc=4,
                    drop_path=0., norm_layer = lambda: tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5), 
                    context_len=2, name='TGMTRTransformer', packet_loss = 0):
        super().__init__(name=name)
        self.packet_loss = packet_loss
        self.dim = dim
        self.num_layers = num_layers
        self.window_size_dec = window_size_dec
        self.layers = []
        for i in range(num_layers):
            # 动态计算 3D 的 shift_size
            if i % 2 == 0:
                # 偶数层：完全不偏移
                current_shift_size = (0, 0, 0) 
            else:
                # 奇数层：时间维度不偏(0)，空间高宽偏一半(4, 4)
                current_shift_size = (0, window_size[1] // 2, window_size[2] // 2)
            self.layers.append(
                VideoSwinTransformerBlock(dim=dim,
                                     num_heads=num_heads,
                                     window_size=window_size,
                                     shift_size=current_shift_size, #第 0、2、4、6、8、10 层使用 不偏移窗口  第 1、3、5、7、9、11 层使用 窗口偏移（shifted window）
                                     mlp_ratio=mlp_ratio,
                                     qkv_bias=qkv_bias, qk_scale=qk_scale,
                                     drop=drop, attn_drop=attn_drop,
                                     drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,))
        self.delta = _LATENT_NORM_FAC
        self.embedding_layer = auxiliary_layers.make_embedding_layer(latent_dim, dim)
        self.post_embedding_norm = tf.keras.layers.LayerNormalization(
            axis=-1, epsilon=1e-5, name="after_embedding")
        self.dec_position = auxiliary_layers.LearnedPosition(
            "dec", window_size_dec**2, dim)
        # self.enc_position_joint = auxiliary_layers.LearnedPosition(
        #     "enc_joint", window_size_enc**2 * context_len, dim)
        self.patcher = patcher.Patcher(window_size_dec, "REFLECT")
        
        self.prediction_head = tf.keras.Sequential([
            tf.keras.layers.Conv2D(filters=dim * 4, kernel_size=1, strides=1,padding='same', data_format='channels_first', input_shape=(dim, None, None)),
            tf.keras.layers.Activation('gelu'),
            tf.keras.layers.Conv2D(filters=dim * 4, kernel_size=1, strides=1, padding='same', data_format='channels_first'),
            tf.keras.layers.Activation('gelu'),
            tf.keras.layers.Conv2D(filters=latent_dim, kernel_size=1, strides=1, padding='same', data_format='channels_first'),])    
        self.mask_token = tf.Variable(tf.zeros((1, latent_dim, 1, 1)), trainable=True, name="mask_token")

    def _embed_latent_q(self, latent_q): 
        latent_q = latent_q / _LATENT_NORM_FAC  #shepae = (b', seq_len, num_channels)
        latent_q = self.embedding_layer(latent_q)
        latent_q = self.post_embedding_norm(latent_q)
        return self.dec_position(latent_q)
    
    def generate_random_mask(self, latent, r):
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
    
    def forward_with_given_mask(self, latent_q, encoded_previous_latent, mask, h, w, training=None):
        B, C, H ,W = latent_q.shape  #(H, W) = (16, 16)
        x_masked = latent_q * mask + self.mask_token * (1 - mask)
        x_masked = tf.transpose(x_masked, [0, 2, 3, 1])  #(B, C, H, W) --> (B, H, W, C)
        x_masked_emb = self._embed_latent_q(x_masked)
        tf.debugging.assert_shapes([
            (encoded_previous_latent, ("B", "seq_len_enc", "d_model")),
            (x_masked_emb, ("B", "seq_len_dec", "d_model")),])
        for _, layer in enumerate(self.layers):
            x_masked_emb = layer(latent=x_masked_emb, enc_output=encoded_previous_latent, input_resolution=(4, 4), training=training)
        x_out = tf.transpose(x_masked_emb, [0, 3, 1, 2]) #(B, H, W, C) --> (B, C, H, W)
        latent_pred = self.prediction_head(x_out)
        # return probs, means, scales, latent_pred
        return latent_pred

    def forward_with_random_mask(self, latent_unquantized, encoded_previous_latent, masked_ratio=None, training=None):
        latent_unquantized = tf.transpose(latent_unquantized, [0, 3, 1, 2])  #(B, H, W, C) --> (B, C, H, W)
        B, C, H ,W = latent_unquantized.shape
        #encoded_previous_latent = tf.concat(encoded_seqs, axis=-2)
        half = float(0.5)
        noise = tf.random.uniform(shape=tf.shape(latent_unquantized), minval=-half, maxval=half, dtype=latent_unquantized.dtype)
        latent_noise = latent_unquantized + noise
        latent_q = tfc.round_st(latent_unquantized)       

        if masked_ratio is not None:
            r = int(masked_ratio * H * W)
        else:
            r = math.floor(np.random.uniform(0.05, 0.99) * H * W)  # drop probability   生成要被mask的点数
        # ratios = [p / 100 for p in range(80, 9, -10)]  # [0.7, 0.6, 0.5, ..., 0.1]
        # r_list = [int(ratio * H * W) for ratio in ratios]
        r_test = int(self.packet_loss * H * W)
        if training:
            r = r
        else:
            r = r_test
        mask = self.generate_random_mask(latent_q, r)
        #mask = generate_random_mask(latent_q, r_list[3])
        packet_loss = tf.reduce_mean(tf.cast(mask == 0, tf.float32))
        #mask_params = mask.unsqueeze(0).repeat(3, 1, 1, 1, 1)  #(3, b', 192, 16, 16)
        mask_params = tf.tile(tf.expand_dims(mask, axis=0), [3, 1, 1, 1, 1]) #(3, b', 192, 16, 16)
        latent_pred = self.forward_with_given_mask(latent_q, encoded_previous_latent, mask, H, W, training=training)
        latent_pred = latent_q * mask + latent_pred * (1 - mask)
        #print(latent_pred.shape)
        return latent_pred, packet_loss, mask  