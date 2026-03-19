import tensorflow as tf
import numpy as np

class TilePacketizer(tf.keras.layers.Layer):
    def __init__(self, tile_size=4, channels=192):
        super().__init__()
        self.tile_size = tile_size
        self.channels = channels
        
        # 定义一个可学习的 Mask Token，用于填充丢失的包
        # 形状对应一个完整的 Tile [tile_size, tile_size, C]
        self.mask_token = self.add_weight(
            name="mask_token",
            shape=(1, tile_size, tile_size, channels),
            initializer="zeros", # 或者用 random_normal
            trainable=True
        )

    def pad_if_needed(self, latents):
        """
        如果 Latents 的长宽不能被 tile_size 整除，进行 Padding。
        返回: padded_latents, (original_h, original_w)
        """
        shape = tf.shape(latents)
        h, w = shape[1], shape[2]
        
        # 计算需要 pad 多少
        pad_h = (self.tile_size - (h % self.tile_size)) % self.tile_size
        pad_w = (self.tile_size - (w % self.tile_size)) % self.tile_size
        
        paddings = [[0, 0], [0, pad_h], [0, pad_w], [0, 0]]
        padded_latents = tf.pad(latents, paddings, mode="CONSTANT", constant_values=0)
        
        return padded_latents, (h, w)

    def pack(self, latents):
        """
        【第一步：分块】
        将 [B, H, W, C] 转换为 [B * N_tiles, tile_size, tile_size, C]
        这样每个 Tile 在后续网络中都是独立的 Sample。
        """
        # 1. 先 Padding 保证能整除
        padded_latents, original_size = self.pad_if_needed(latents)
        
        pad_shape = tf.shape(padded_latents) # [B, H_pad, W_pad, C]
        B = pad_shape[0]
        H_pad = pad_shape[1]
        W_pad = pad_shape[2]
        C = pad_shape[3]

        # 2. Reshape 分离出 Tile 维度
        # [B, grid_h, tile_h, grid_w, tile_w, C]
        latents_reshaped = tf.reshape(
            padded_latents, 
            [B, H_pad // self.tile_size, self.tile_size, W_pad // self.tile_size, self.tile_size, C]
        )

        # 3. Transpose 交换维度，把 grid 放在前面
        # [B, grid_h, grid_w, tile_h, tile_w, C]
        latents_transposed = tf.transpose(latents_reshaped, [0, 1, 3, 2, 4, 5])

        # 4. Flatten 合并 Batch 和 Grid 维度，形成独立的 "Packets"
        # [B * Total_Tiles, tile_h, tile_w, C]
        packets = tf.reshape(latents_transposed, [-1, self.tile_size, self.tile_size, C])
        # [B, tile_szie ** 2, C]
        packets = tf.reshape(packets, [-1, self.tile_size ** 2, C])
        
        # 保存元数据以便恢复
        metadata = {
            'batch_size': B,
            'grid_h': H_pad // self.tile_size,
            'grid_w': W_pad // self.tile_size,
            'original_h': original_size[0],
            'original_w': original_size[1]
        }
        
        return packets, metadata

    def unpack(self, packets, metadata):
        """
        【第三步：重组】
        将独立的 Packets 拼回完整的大图 [B, H, W, C]
        """
        # packets shape: [N_total, tile, tile, c]
        
        B = metadata['batch_size']
        grid_h = metadata['grid_h']
        grid_w = metadata['grid_w']
        tile = self.tile_size
        C = self.channels

        # 1. 恢复维度结构
        # [B, grid_h, grid_w, tile, tile, c]
        reshaped = tf.reshape(packets, [B, grid_h, grid_w, tile, tile, C])
        
        # 2. 交换回 spatial 顺序
        # [B, grid_h, tile, grid_w, tile, c]
        transposed = tf.transpose(reshaped, [0, 1, 3, 2, 4, 5])
        
        # 3. 合并 spatial 维度
        # [B, H_pad, W_pad, c]
        full_image = tf.reshape(transposed, [B, grid_h * tile, grid_w * tile, C])
        
        # 4. 去除 Padding (Crop)
        orig_h = metadata['original_h']
        orig_w = metadata['original_w']
        full_image = full_image[:, :orig_h, :orig_w, :]
        
        return full_image

    def simulate_transmission(self, packets, loss_rate=0.1):
        """
        【第二步：模拟传输与丢包】
        模拟 Packet Erasure Channel。丢包的地方填入 Mask Token。
        """
        # 生成随机 Mask (1 = keep, 0 = drop)
        # 形状 [N_packets, 1, 1, 1] 方便广播
        num_packets = tf.shape(packets)[0]
        random_val = tf.random.uniform([num_packets, 1, 1, 1])
        keep_mask = tf.cast(random_val > loss_rate, dtype=packets.dtype)
        
        # 记录丢包位置 (用于调试或后续分析)
        # lost_mask: 1 表示丢了，0 表示没丢
        lost_mask_indicator = 1.0 - keep_mask
        
        # 关键逻辑：如果是丢包，用 Mask Token 替换；如果没丢，保持原样
        # mask_token 广播到 [N, tile, tile, C]
        masked_packets = packets * keep_mask + self.mask_token * (1 - keep_mask)
        
        return masked_packets, lost_mask_indicator