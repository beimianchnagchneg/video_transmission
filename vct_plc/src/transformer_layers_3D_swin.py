import tensorflow as tf
import numpy as np

class Mlp(tf.keras.layers.Layer):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0., act_layer=tf.nn.gelu, name='mlp'):
        super().__init__(name=name)
        if out_features is None:
            out_features = in_features
        self.fc1 = tf.keras.layers.Dense(hidden_features)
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

class Identity(tf.keras.layers.Layer):
    def call(self, x, training=None):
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
        
        # ！！！核心神仙代码 ！！！
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        
        random_tensor = keep_prob + tf.random.uniform(shape, dtype=x.dtype)
        binary_tensor = tf.floor(random_tensor)
        return tf.math.divide(x, keep_prob) * binary_tensor

def to_3tuple(x):
    return (x, x, x) if isinstance(x, int) else x

def window_partition_3d(x, window_size):
    """
    Args:
        x: (B, T, H, W, C)
        window_size (tuple): (Wt, Wh, Ww)
    Returns:
        windows: (num_windows*B, Wt*Wh*Ww, C)
    """
    B, T, H, W, C = tf.unstack(tf.shape(x))
    Wt, Wh, Ww = window_size
    
    # 划分 3D 窗口
    x = tf.reshape(x, [B, T // Wt, Wt, H // Wh, Wh, W // Ww, Ww, C])
    # 调整维度顺序: (B, T//Wt, H//Wh, W//Ww, Wt, Wh, Ww, C)
    x = tf.transpose(x, [0, 1, 3, 5, 2, 4, 6, 7])
    # 展平窗口内部
    windows = tf.reshape(x, [-1, Wt * Wh * Ww, C])
    return windows

def window_reverse_3d(windows, window_size, B, T, H, W):
    """
    Args:
        windows: (num_windows*B, Wt*Wh*Ww, C)
        window_size (tuple): (Wt, Wh, Ww)
    Returns:
        x: (B, T, H, W, C)
    """
    Wt, Wh, Ww = window_size
    C = tf.shape(windows)[-1]
    
    # 恢复 3D 结构
    x = tf.reshape(windows, [B, T // Wt, H // Wh, W // Ww, Wt, Wh, Ww, C])
    # 调回原来的维度顺序
    x = tf.transpose(x, [0, 1, 4, 2, 5, 3, 6, 7])
    x = tf.reshape(x, [B, T, H, W, C])
    return x

class WindowAttention3D(tf.keras.layers.Layer):
    """ 3D Window based multi-head self attention (W-MSA) """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0., **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.window_size = window_size  # (Wt, Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale if qk_scale is not None else head_dim ** -0.5

        # 3D 相对位置偏置表
        rel_pos_table_shape = (
            (2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1), 
            num_heads
        )
        self.relative_position_bias_table = self.add_weight(
            "relative_position_bias_table",
            shape=rel_pos_table_shape,
            initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True
        )

        # 构建 3D 相对位置索引
        coords_t = np.arange(self.window_size[0])
        coords_h = np.arange(self.window_size[1])
        coords_w = np.arange(self.window_size[2])
        coords = np.stack(np.meshgrid(coords_t, coords_h, coords_w, indexing="ij"))  # 3, Wt, Wh, Ww
        coords_flatten = np.reshape(coords, (3, -1))  # 3, Wt*Wh*Ww
        
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 3, N, N
        relative_coords = np.transpose(relative_coords, (1, 2, 0))  # N, N, 3
        
        # 将坐标偏移到正数区间
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1
        
        # 计算 1D 的绝对索引
        relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        relative_coords[:, :, 1] *= (2 * self.window_size[2] - 1)
        relative_position_index = relative_coords.sum(-1)  # N, N
        
        self.relative_position_index = tf.constant(relative_position_index, dtype=tf.int32)

        self.qkv = tf.keras.layers.Dense(dim * 3, use_bias=qkv_bias)
        self.attn_drop = tf.keras.layers.Dropout(attn_drop)
        self.proj = tf.keras.layers.Dense(dim)
        self.proj_drop = tf.keras.layers.Dropout(proj_drop)
        self.softmax = tf.keras.layers.Softmax(axis=-1)

    def call(self, x, mask=None, training=None):
        B_, N, C = tf.unstack(tf.shape(x))
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [B_, N, 3, self.num_heads, C // self.num_heads])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = tf.matmul(q, k, transpose_b=True)

        # 添加 3D 相对位置偏置
        relative_position_bias = tf.gather(
            self.relative_position_bias_table,
            tf.reshape(self.relative_position_index, [-1])
        )
        relative_position_bias = tf.reshape(
            relative_position_bias,
            [N, N, self.num_heads]
        )
        relative_position_bias = tf.transpose(relative_position_bias, [2, 0, 1])
        attn = attn + tf.expand_dims(relative_position_bias, 0)

        if mask is not None:
            nW = tf.shape(mask)[0]
            attn = tf.reshape(attn, [B_ // nW, nW, self.num_heads, N, N])
            mask = tf.expand_dims(tf.expand_dims(mask, 1), 0)
            attn = attn + mask
            attn = tf.reshape(attn, [-1, self.num_heads, N, N])
            
        attn = self.softmax(attn)
        attn = self.attn_drop(attn, training=training)

        x = tf.matmul(attn, v)
        x = tf.transpose(x, [0, 2, 1, 3])
        x = tf.reshape(x, [B_, N, C])
        x = self.proj(x)
        x = self.proj_drop(x, training=training)
        return x
    
class VideoSwinTransformerBlock(tf.keras.layers.Layer):
    def __init__(self, dim, num_heads, window_size=(3, 8, 8), shift_size=(0, 0, 0),
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=tf.nn.gelu, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        # 默认 window size 为 3D: (Time, Height, Width)
        self.window_size = to_3tuple(window_size)
        self.shift_size = to_3tuple(shift_size)
        self.mlp_ratio = mlp_ratio
        
        # 确保 shift 小于 window
        for i in range(3):
            assert 0 <= self.shift_size[i] < self.window_size[i], "shift_size must in 0-window_size"

        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.attn = WindowAttention3D(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
            
        self.drop_path = StochasticDepth(drop_path) if drop_path > 0. else Identity()
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        
        # 用于缓存计算好的 3D Mask，避免每个 batch 重复计算
        self._cached_mask_shape = None
        self._cached_attn_mask = None

    def _get_attn_mask(self, D, H, W):
        """动态生成 3D 掩码，适应 padding 后的张量尺寸"""
        if any(s > 0 for s in self.shift_size):
            # 检查是否命中缓存
            if self._cached_mask_shape == (D, H, W):
                return self._cached_attn_mask
                
            img_mask = np.zeros((1, D, H, W, 1), dtype=np.float32)
            d_slices = (slice(0, -self.window_size[0]), slice(-self.window_size[0], -self.shift_size[0]), slice(-self.shift_size[0], None)) if self.shift_size[0] > 0 else (slice(0, None),)
            h_slices = (slice(0, -self.window_size[1]), slice(-self.window_size[1], -self.shift_size[1]), slice(-self.shift_size[1], None)) if self.shift_size[1] > 0 else (slice(0, None),)
            w_slices = (slice(0, -self.window_size[2]), slice(-self.window_size[2], -self.shift_size[2]), slice(-self.shift_size[2], None)) if self.shift_size[2] > 0 else (slice(0, None),)
            
            cnt = 0
            for d in d_slices:
                for h in h_slices:
                    for w in w_slices:
                        img_mask[:, d, h, w, :] = cnt
                        cnt += 1
                        
            mask_windows = window_partition_3d(tf.convert_to_tensor(img_mask), self.window_size)
            mask_windows = tf.reshape(mask_windows, [-1, self.window_size[0] * self.window_size[1] * self.window_size[2]])
            attn_mask = tf.expand_dims(mask_windows, 1) - tf.expand_dims(mask_windows, 2)
            attn_mask = tf.where(attn_mask != 0, tf.constant(-100.0, dtype=tf.float32), tf.constant(0.0, dtype=tf.float32))
            
            self._cached_mask_shape = (D, H, W)
            self._cached_attn_mask = attn_mask
            return attn_mask
        else:
            return None

    def call(self, x, training=None):
        """
        输入 x 形状必须为: (B, Time, H, W, C)
        例如: 将 ref_prev2, ref_prev1, current 堆叠后输入。
        """
        B, T0, H0, W0, C = tf.unstack(tf.shape(x))
        shortcut = x
        
        x = self.norm1(x)
        
        # 3D Padding: 保证时间、长、宽能被 window_size 整除
        pad_t = (self.window_size[0] - T0 % self.window_size[0]) % self.window_size[0]
        pad_b = (self.window_size[1] - H0 % self.window_size[1]) % self.window_size[1]
        pad_r = (self.window_size[2] - W0 % self.window_size[2]) % self.window_size[2]
        
        if pad_t > 0 or pad_b > 0 or pad_r > 0:
            # 注意：padding mode 'CONSTANT' 补 0 通常是最安全的，避免边界乱套
            paddings = tf.constant([[0, 0], [0, pad_t], [0, pad_b], [0, pad_r], [0, 0]])
            x = tf.pad(x, paddings, mode='CONSTANT')
            
        T, H, W = T0 + pad_t, H0 + pad_b, W0 + pad_r

        # 3D Cyclic Shift
        if any(s > 0 for s in self.shift_size):
            shifted_x = tf.roll(x, shift=[-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]], axis=[1, 2, 3])
            mask = self._get_attn_mask(T, H, W)
        else:
            shifted_x = x
            mask = None

        # Partition 3D windows
        x_windows = window_partition_3d(shifted_x, self.window_size)
        
        # 3D Attention
        attn_windows = self.attn(x_windows, mask=mask, training=training)
        
        # Reverse 3D windows
        shifted_x = window_reverse_3d(attn_windows, self.window_size, B, T, H, W)

        # Reverse 3D cyclic shift
        if any(s > 0 for s in self.shift_size):
            x = tf.roll(shifted_x, shift=[self.shift_size[0], self.shift_size[1], self.shift_size[2]], axis=[1, 2, 3])
        else:
            x = shifted_x

        # 移除 3D Padding
        if pad_t > 0 or pad_b > 0 or pad_r > 0:
            x = x[:, :T0, :H0, :W0, :]
            
        # 此时 x 的形状完美恢复为 (B, Time, H, W, C)
        
        # FFN (残差连接 + MLP)
        x = shortcut + self.drop_path(x, training=training)
        x = x + self.drop_path(self.mlp(self.norm2(x), training=training), training=training)
        
        # 就是这么简洁，没有交叉注意力了！
        return x