import tensorflow as tf
import numpy as np

class Mlp(tf.keras.layers.Layer):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0., act_layer=tf.nn.gelu, name='mlp'):
        super().__init__(name=name)
        if out_features is None:
            out_features = in_features
        self.fc1 = tf.keras.layers.Dense(hidden_features, input_shape=(in_features,))
        self.act = act_layer
        self.fc2 = tf.keras.layers.Dense(out_features)
        self.drop = tf.keras.layers.Dropout(drop)

    def call(self, x, training=False):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x, training=training)
        x = self.fc2(x)
        x = self.drop(x, training=training)
        return x

class StochasticDepth(tf.keras.layers.Layer):
    """DropPath (Stochastic Depth) for Keras."""
    def __init__(self, drop_prob, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob

    def call(self, x, training=None):
        if (not training) or self.drop_prob == 0.:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        random_tensor = keep_prob + tf.random.uniform(shape, dtype=x.dtype)
        binary_tensor = tf.floor(random_tensor)
        return tf.math.divide(x, keep_prob) * binary_tensor
    
def to_2tuple(x):
    return (x, x) if isinstance(x, int) else x

def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = tf.unstack(tf.shape(x))
    x = tf.reshape(x, [B, H // window_size, window_size, W // window_size, window_size, C])
    x = tf.transpose(x, [0, 1, 3, 2, 4, 5])  # (B, H//ws, W//ws, ws, ws, C)
    windows = tf.reshape(x, [-1, window_size, window_size, C])
    return windows

def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    # 计算 batch size
    B = tf.shape(windows)[0] // (H * W // window_size // window_size)
    x = tf.reshape(windows, [B, H // window_size, W // window_size, window_size, window_size, -1])
    x = tf.transpose(x, [0, 1, 3, 2, 4, 5])  # (B, H//ws, ws, W//ws, ws, C)
    x = tf.reshape(x, [B, H, W, -1])
    return x

class WindowAttention(tf.keras.layers.Layer):
    """
    Window based multi-head self attention (W-MSA) with relative position bias.
    Supports both shifted and non-shifted window.
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0., **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale if qk_scale is not None else head_dim ** -0.5
        # Relative position bias table
        rel_pos_table_shape = ((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        self.relative_position_bias_table = self.add_weight(
            "relative_position_bias_table",
            shape=rel_pos_table_shape,
            initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True
        )
        # Pair-wise relative position index for each token inside the window
        coords_h = np.arange(self.window_size[0])
        coords_w = np.arange(self.window_size[1])
        coords = np.stack(np.meshgrid(coords_h, coords_w, indexing="ij"))  # 2, Wh, Ww
        coords_flatten = np.reshape(coords, (2, -1))  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = np.transpose(relative_coords, (1, 2, 0))  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.relative_position_index = tf.constant(relative_position_index, dtype=tf.int32)
        # Layers
        self.qkv = tf.keras.layers.Dense(dim * 3, use_bias=qkv_bias)
        self.attn_drop = tf.keras.layers.Dropout(attn_drop)
        self.proj = tf.keras.layers.Dense(dim)
        self.proj_drop = tf.keras.layers.Dropout(proj_drop)
        self.softmax = tf.keras.layers.Softmax(axis=-1)

    def call(self, x, mask=None, training=None):
        """
        x: (num_windows*B, N, C)
        mask: (num_windows, N, N) or None
        """
        B_, N, C = tf.unstack(tf.shape(x))
        qkv = self.qkv(x)  # (B_, N, 3*dim)
        qkv = tf.reshape(qkv, [B_, N, 3, self.num_heads, C // self.num_heads])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])  # (3, B_, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B_, num_heads, N, head_dim)

        q = q * self.scale
        attn = tf.matmul(q, k, transpose_b=True)  # (B_, num_heads, N, N)

        # Add relative position bias
        relative_position_bias = tf.gather(
            self.relative_position_bias_table,
            tf.reshape(self.relative_position_index, [-1])
        )
        relative_position_bias = tf.reshape(
            relative_position_bias,
            [self.window_size[0] * self.window_size[1],
             self.window_size[0] * self.window_size[1],
             self.num_heads]
        )
        relative_position_bias = tf.transpose(relative_position_bias, [2, 0, 1])  # (num_heads, N, N)
        attn = attn + tf.expand_dims(relative_position_bias, 0)  # (B_, num_heads, N, N)

        if mask is not None:
            nW = tf.shape(mask)[0]
            attn = tf.reshape(attn, [B_ // nW, nW, self.num_heads, N, N])
            mask = tf.expand_dims(tf.expand_dims(mask, 1), 0)  # (1, nW, 1, N, N)
            attn = attn + mask
            attn = tf.reshape(attn, [-1, self.num_heads, N, N])
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn, training=training)
        x = tf.matmul(attn, v)  # (B_, num_heads, N, head_dim)
        x = tf.transpose(x, [0, 2, 1, 3])  # (B_, N, num_heads, head_dim)
        x = tf.reshape(x, [B_, N, C])
        x = self.proj(x)
        x = self.proj_drop(x, training=training)
        return x
    
class WindowMultiHeadAttention(tf.keras.layers.Layer):
  """Windowed multi-head attention."""
  def __init__(self, d_model, num_heads, attn_drop = 0., proj_drop = 0., name = "Windowedmultiheadattention",):
    super().__init__(name=name)
    self._d_model = d_model
    self._num_heads = num_heads
    if d_model % num_heads != 0:
      raise ValueError(
          f"Size of hidden units ({d_model}) not divisible by number "
          f"of head ({num_heads}).")
    head_dim = d_model // num_heads
    self._attn_scale = head_dim**(-0.5)

    def _dense(name):  #dense就是全连接层
      return tf.keras.layers.Dense(
          units=d_model,
          use_bias=True,
          kernel_initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
          name=name)

    self._q, self._k, self._v = map(_dense, ("query", "key", "value"))
    self._attn_drop = tf.keras.layers.Dropout(rate=attn_drop, name="attention_dropout")
    self._proj = tf.keras.layers.Dense(
        units=d_model,
        kernel_initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
        name="projection")
    self._proj_drop = tf.keras.layers.Dropout(rate=proj_drop, name="proj_dropout")
    self._softmax = tf.nn.softmax

  def call(self, v, k, q, *, mask, training = True):
    """Forward calls.
    Note that seq_len_kv must be an integer multiple of seq_len_q.
    Args:
      v: (*b, seq_len_kv, C) inputs.
      k: (*b, seq_len_kv, C) inputs.
      q: (*b, seq_len_q, C) inputs.
      mask: Optional mask, must broadcast to (*b, num_heads, seq_len_q,
        seq_len_q), and must be in {0, 1}, 1s will be masked.
      training: Whether training mode or not
    Returns:
      Output tensor of shape (*b, seq_len_q, C), as well as the
      attention matrix used, shape (*b, seq_len_q, seq_len_kv).
    """
    tf.debugging.assert_shapes([
        (v, ("*", "seq_len_kv", "dv_model")),
        (k, ("*", "seq_len_kv", "dv_model")),
        (q, ("*", "seq_len_q", "d_model")),
    ])
    *b, seq_len_q, c = q.shape
    assert c == self._d_model, (c, self._d_model)
    seq_len_kv = v.shape[-2]
    blowup = seq_len_kv // seq_len_q

    def _apply_and_reshape(network, inp):
      # *b, seq_len, d_model
      otp = network(inp)
      # *b, seq_len, num_heads, d_model//num_heads
      otp = tf.reshape(otp, (*b, -1, self._num_heads, c // self._num_heads))
      # *b, num_heads, seq_len, d_model//num_heads
      return tf.einsum("...nhd->...hnd", otp)

    q = _apply_and_reshape(self._q, q)
    k = _apply_and_reshape(self._k, k)
    v = _apply_and_reshape(self._v, v)

    q = q * self._attn_scale
    # *b, num_heads, seq_len_q, seq_len_kv
    attn = tf.matmul(q, k, transpose_b=True)

    if mask is not None:
      if mask.shape[-2:] != (seq_len_q, seq_len_q):
        # Note that we only mask for self-attention in the decoder,
        # where the attention matrix will have o
        # shape (..., seq_len_q, seq_len_q).
        raise ValueError(f"Invalid mask shape: {mask.shape}.")

      # Here, we add the mask to the attention with a large negative multiplier,
      # since this goes into a softmax and we want to disable the masked
      # entries.
      tile_pattern = [1] * mask.shape.rank
      tile_pattern[-1] = blowup
      attn = attn + tf.tile(mask, tile_pattern) * -1e6

    # *b, num_heads, seq_len, seq_len
    attn = self._softmax(attn)
    if mask is not None:
      # We use the mask again, to be double sure that no masked dimension
      # affects the output.
      keep = 1 - mask
      attn *= tf.tile(keep, tile_pattern)

    attn = self._attn_drop(attn, training=training)

    # *b, num_heads, seq_len_q, d_model//num_heads
    features = tf.matmul(attn, v)
    assert features.shape == (*b, self._num_heads, seq_len_q,
                              c // self._num_heads)
    # Switch num_heads, seq_len_q dimensions.
    features = tf.einsum("...hnd->...nhd", features)
    # Merge num_heads, seq_len_q dimensions
    features = tf.reshape(features, (*b, seq_len_q, self._d_model))
    features = self._proj(features)
    features = self._proj_drop(features, training=training)
    assert features.shape == (*b, seq_len_q, c)
    return features, attn
    
class Identity(tf.keras.layers.Layer):
    def call(self, x, training=None):
        return x

class SwinTransformerBlock(tf.keras.layers.Layer):
    def __init__(self, dim, num_heads, window_size=2, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=tf.nn.gelu, norm_layer=None, input_resolution=(4, 4), **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = StochasticDepth(drop_path) if drop_path > 0. else Identity()
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.norm3 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.cross_attn = WindowMultiHeadAttention(d_model=dim, num_heads=16, attn_drop = 0., proj_drop = 0.)
        self.norm4 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.mlp1 = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # Attention mask
        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = np.zeros((1, H, W, 1), dtype=np.float32)
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(tf.convert_to_tensor(img_mask), self.window_size)
            mask_windows = tf.reshape(mask_windows, [-1, self.window_size * self.window_size])
            attn_mask = tf.expand_dims(mask_windows, 1) - tf.expand_dims(mask_windows, 2)
            attn_mask = tf.where(attn_mask != 0, tf.constant(-100.0, dtype=tf.float32), tf.constant(0.0, dtype=tf.float32))
        else:
            attn_mask = None
        self.attn_mask = attn_mask

    def call(self, latent, enc_output, input_resolution=None, training=None):
        # x: (B, L, C)
        x = latent
        input_resolution = input_resolution or self.input_resolution
        H0, W0 = input_resolution
        B = tf.shape(x)[0]
        L = tf.shape(x)[1]
        C = tf.shape(x)[2]
        shortcut = x
        x = self.norm1(x)
        # reshape to (B, H, W, C)
        x = tf.reshape(x, [B, H0, W0, C])
        # pad if needed
        pad_b = (self.window_size - H0 % self.window_size) % self.window_size
        pad_r = (self.window_size - W0 % self.window_size) % self.window_size
        if pad_b > 0 or pad_r > 0:
            paddings = tf.constant([[0, 0], [0, pad_b], [0, pad_r], [0, 0]])
            x = tf.pad(x, paddings, mode='REFLECT')
        H = H0 + pad_b
        W = W0 + pad_r
        # cyclic shift
        if self.shift_size > 0:
            shifted_x = tf.roll(x, shift=[-self.shift_size, -self.shift_size], axis=[1, 2])
            mask = self.attn_mask
        else:
            shifted_x = x
            mask = None
        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # (nW*B, window_size, window_size, C)
        x_windows = tf.reshape(x_windows, [-1, self.window_size * self.window_size, C])  # (nW*B, window_size*window_size, C)
        # attention
        attn_windows = self.attn(x_windows, mask=mask, training=training)  # (nW*B, window_size*window_size, C)
        # merge windows
        attn_windows = tf.reshape(attn_windows, [-1, self.window_size, self.window_size, C])
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # (B, H, W, C)
        # reverse cyclic shift
        if self.shift_size > 0:
            x = tf.roll(shifted_x, shift=[self.shift_size, self.shift_size], axis=[1, 2])
        else:
            x = shifted_x
        # remove paddings
        if pad_b > 0 or pad_r > 0:
            x = x[:, :H0, :W0, :]
        x = tf.reshape(x, [B, H0 * W0, C])
        # FFN
        x = shortcut + self.drop_path(x, training=training)
        x = x + self.drop_path(self.mlp(self.norm2(x), training=training), training=training)
        shortcut = x
        x = self.norm3(x)
        #corss_attn
        x, _ = self.cross_attn(v=enc_output, k=enc_output, q=x, mask=None, training=training)
        #FFN
        x = shortcut + self.drop_path(x, training=training)
        output = x + self.drop_path(self.mlp1(self.norm4(x), training=training), training=training)
        return output