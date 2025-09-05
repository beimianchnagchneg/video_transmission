import tensorflow as tf
import tensorflow_compression as tfc

class HyperpriorOnly(tf.keras.Model):
    def __init__(self, latent_channels=192, hyper_channels=192):
        super().__init__()
        # Hyper encoder / decoder
        self.h_a = tf.keras.Sequential([
            tf.keras.layers.Conv2D(hyper_channels, 3, strides=1, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(hyper_channels, 5, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(hyper_channels, 5, strides=2, padding="same", activation=None),
        ])
        self.h_s = tf.keras.Sequential([
            tf.keras.layers.Conv2DTranspose(hyper_channels, 5, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2DTranspose(hyper_channels, 5, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(latent_channels * 2, 3, strides=1, padding="same", activation=None),
        ])
        # Entropy bottleneck for z
        self.entropy_bottleneck = tfc.EntropyBottleneck()
        # Gaussian conditional for y
        self.gaussian_conditional = tfc.GaussianConditional(None)

    def call(self, y, training=True):
        # y: 主编码器 GA(x) 的输出 (B,H,W,C)
        z = self.h_a(tf.abs(y))
        z_hat, z_likelihoods = self.entropy_bottleneck(z, training=training)

        params = self.h_s(z_hat)
        scales, means = tf.split(params, num_or_size_splits=2, axis=-1)

        # 概率
        likelihoods = self.gaussian_conditional.likelihood(y, scales, means)

        # rate = -log2(likelihood)
        r = -tf.reduce_sum(tf.math.log(likelihoods) / tf.math.log(2.0))

        return r, (scales, means), z_likelihoods
