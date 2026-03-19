import tensorflow as tf
import tensorflow_compression as tfc
import tensorflow_probability as tfp

class Hyperprior(tf.keras.Model):
    def __init__(self, latent_channels=192, hyper_channels=192):
        super().__init__()
        # 1. Hyper Encoder: 提取超先验 z
        self.h_a = tf.keras.Sequential([
            tf.keras.layers.Conv2D(hyper_channels, 3, strides=1, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(hyper_channels, 5, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(hyper_channels, 5, strides=2, padding="same", activation=None)
        ])

        # 2. Hyper Decoder: 从 z_hat 预测 y 的高斯参数 (均值和方差)
        self.h_s = tf.keras.Sequential([
            tf.keras.layers.Conv2DTranspose(hyper_channels, 5, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2DTranspose(hyper_channels, 5, strides=2, padding="same", activation="relu"),
            # 输出通道数为 latent_channels 的 2 倍
            tf.keras.layers.Conv2D(latent_channels * 2, 3, strides=1, padding="same", activation=None)
        ])

        # 3. 极简且强大的 Entropy Bottleneck (替代原来受限的 Normal Prior)
        self.entropy_bottleneck = tfc.EntropyBottleneck()

    def call(self, y, training=True):
        # 1. 计算超先验 z
        z = self.h_a(tf.abs(y))
        # 2. 压缩 z 得到 z_hat 和 z 的概率
        z_hat, z_likelihoods = self.entropy_bottleneck(z, training=training)
        # 3. 预测 y 的高斯参数
        params = self.h_s(z_hat)
        means, scales = tf.split(params, num_or_size_splits=2, axis=-1)
        # 【核心防御 1】强制方差下限，彻底消灭 log(0) 带来的 NaN 崩溃
        scales = tf.math.maximum(tf.abs(scales), 1e-5)
        # 4. 构建 y 的带噪分布模型
        y_profile = tfc.NoisyNormal(loc=means, scale=scales)
        # 5. 模拟量化与计算真实概率
        if training:
            # 【核心防御 2】训练时加均匀噪声替代四舍五入，完美传递梯度
            half = tf.constant(.5, dtype=y.dtype)
            noise = tf.random.uniform(tf.shape(y), -half, half, dtype=y.dtype)
            y_hat = y + noise
        else:
            # 推理时进行真实的四舍五入
            y_hat = tf.round(y)
        # 计算 y 的概率
        y_likelihoods = y_profile.prob(y_hat)
        # 返回量化后的特征，以及两个码率成分
        return y_hat, y_likelihoods, z_likelihoods