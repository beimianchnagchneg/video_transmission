import tensorflow as tf
import tensorflow_compression as tfc
import tensorflow_probability as tfp

class Hyperprior(tf.keras.Model):
    def __init__(self, latent_channels=192, hyper_channels=192):
        super().__init__()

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

        # ⚡ prior 改成 rank=1 (只包含通道)
        prior = tfp.distributions.Normal(
            loc=tf.zeros([hyper_channels]), 
            scale=tf.ones([hyper_channels])
        )

        self.entropy_bottleneck = tfc.entropy_models.ContinuousBatchedEntropyModel(
            prior=prior,
            coding_rank=3  # 对 B,H,W,C 输入
        )

    def call(self, y, training=True):
        z = self.h_a(tf.abs(y))
        z_hat, z_likelihoods = self.entropy_bottleneck(z, training=training)

        params = self.h_s(z_hat)
        scales, means = tf.split(params, num_or_size_splits=2, axis=-1)

        dist = tfp.distributions.Normal(loc=means, scale=scales)
        likelihoods = dist.prob(y)
        likelihoods = tf.clip_by_value(likelihoods, 1e-9, 1.0)

        r = -tf.reduce_sum(tf.math.log(likelihoods) / tf.math.log(2.0))

        return r
