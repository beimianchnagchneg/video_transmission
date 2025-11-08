import os
import math
import numpy as np
import torch
import cv2
import pyldpc
import lpips
import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from torchvision.utils import save_image
from torch.nn import functional as F
from Autoencoder.loss.distortion import *
from Diffusion.image_datasets import load_data
from tqdm import tqdm

# 配置参数类（调整为新流程）
class Config:
    def __init__(self):
        # 数据集和路径配置
        self.dataset_mode = 'cityscapes'
        self.data_dir = 'data/cityscapes'
        self.batch_size = 1
        self.image_size = 256
        self.save_path = 'tmp/awgn/jpeg2000_ldpc_3_2000'
        os.makedirs(self.save_path, exist_ok=True)

        # 信道配置
        self.channel_type = "awgn"  # "awgn"或"rayleigh"
        self.snr = 10  # 信噪比(dB)

        # JPEG2000配置
        self.jpeg2000_quality = 25  # 压缩质量参数

        # LDPC配置（码长固定为64800）
        self.block_length = 2000  # 码长
        self.code_rate = 0.5  # 码率
        self.code_length = int(self.block_length * self.code_rate) + 1# 信息位长度（码长×码率）


# JPEG2000编解码函数（保持不变）
def jpeg2000_encode(image, quality=500):
    """将图像编码为JPEG2000格式"""
    if image.shape[-1] == 3 and image.dtype == np.uint8:
        encode_param = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), quality]
        result, encimg = cv2.imencode('.jp2', image, encode_param)
        if result:
            return encimg  # 返回编码后的字节数据（numpy数组）
    raise ValueError("无法编码图像为JPEG2000格式")

def jpeg2000_decode(encimg):
    """解码JPEG2000图像"""
    decimg = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decimg, cv2.COLOR_BGR2RGB)  # 转换为RGB格式

# LDPC编解码函数（调整码长适配）
def ldpc_encode(config, info_bits):
    """LDPC编码（码长64800）"""
    # 生成LDPC矩阵（基于目标码长）
    d_v = 2  # 变量节点度
    d_c = 4  # 校验节点度
    H, G = pyldpc.make_ldpc(
        config.block_length,  # 码长固定为64800
        d_v, d_c,
        systematic=True,
        sparse=True,
        #seed=42
    )           # H(500, 1000)   G (1000, 501)
    k = G.shape[1]
    # 确保信息位长度与配置匹配（不足则填充，过长则截断）
    if len(info_bits) > k:
        info_bits = info_bits[:k]
    else:
        info_bits = np.pad(
            info_bits,
            (0, k - len(info_bits)),
            mode="constant"
        )
    info_bits = info_bits.astype(np.int64)

    # 编码
    coded_bits = pyldpc.encode(G, info_bits, snr=config.snr)
    return coded_bits, H, G

def ldpc_decode(config, received_bits, H, G):
    """LDPC解码"""
    decoded_bits = pyldpc.decode(H, received_bits, snr=config.snr, maxiter=100)
    message_bits = pyldpc.get_message(G, decoded_bits)
    return message_bits[:G.shape[1]].astype(np.uint8)

def ldpc_encode_block(config, info_block):
    """单块LDPC编码"""
    d_v, d_c = 2, 4
    H, G = pyldpc.make_ldpc(config.block_length, d_v, d_c, systematic=True, sparse=True)            # H(500,1000)   G(1000,501)
    # 填充或截断单块信息位
    k = G.shape[1]
    if len(info_block) > k:
        info_block = info_block[:k]
    else:
        info_block = np.pad(info_block, (0, k - len(info_block)), mode="constant")
    info_block = info_block.astype(np.int64)
    return pyldpc.encode(G, info_block, snr=config.snr), H, G

def ldpc_decode_block(config, received_block, H, G):
    """单块LDPC解码"""
    decoded_block = pyldpc.decode(H, received_block, snr=config.snr, maxiter=100)
    message_block = pyldpc.get_message(G, decoded_block)
    return message_block[:G.shape[1]].astype(np.uint8)

# 信道模型（保持不变）
def channel_transmit(signal, snr_db, channel_type="awgn"):
    """通过高斯或瑞利信道传输信号"""
    snr_linear = 10 ** (snr_db / 10)
    signal_power = np.var(signal) if np.var(signal) != 0 else 1e-6
    noise_std = np.sqrt(signal_power / (2 * snr_linear))

    if channel_type == "awgn":
        noise = np.random.normal(0, noise_std, size=signal.shape)
        received = signal + noise
    elif channel_type == "rayleigh":
        h = np.random.rayleigh(scale=1.0 / np.sqrt(2), size=signal.shape)
        noise = np.random.normal(0, noise_std, size=signal.shape)
        received = h * signal + noise
        received = received / h  # 信道均衡
    else:
        raise ValueError(f"不支持的信道类型: {channel_type}")

    return received


# JPEG2000字节数据与比特流转换（新增核心转换逻辑）
def jpeg2000_bytes_to_bits(encimg):
    """将JPEG2000编码的字节数据转换为比特流"""
    # encimg是numpy数组（uint8类型），直接转换为比特流
    bits = np.unpackbits(encimg).astype(np.int8)  # 每个字节拆分为8位
    return bits


def bits_to_jpeg2000_bytes(bits, original_length):
    """将比特流转换回JPEG2000编码的字节数据"""
    # 确保比特数是8的倍数
    pad_length = (8 - (len(bits) % 8)) % 8
    bits_padded = np.pad(bits, (0, pad_length), mode='constant')

    # 转换为字节数组
    byte_array = np.packbits(np.abs(bits_padded.astype(np.uint8)))

    # 截断到原始JPEG2000编码数据的长度（去除填充）
    return byte_array[:original_length]


# 数据加载函数（保持不变）
# def load_data(config):
#     """加载示例数据"""
#     for _ in range(10):  # 生成10个示例图像
#         image = np.random.randint(0, 256, (config.image_size, config.image_size * 2, 3), dtype=np.uint8)
#         yield (torch.from_numpy(image.transpose(2, 0, 1)) / 127.5 - 1.0).unsqueeze(0), None


# 主评估函数（调整为新流程）
def evaluate(config):
    # 初始化评估指标计算器
    lpips_util = lpips.LPIPS(net='vgg').cuda()
    CalcuSSIM = MS_SSIM(data_range=1., levels=4, channel=3).cuda()
    # 加载数据
    # data = load_data(config)
    data = load_data(
        dataset_mode='cityscapes',
        data_dir='data/cityscapes',
        batch_size=1,
        image_size=256,
        deterministic=True,
        random_crop=False,
        random_flip=False,
        is_train=False
    )

    # 初始化指标累加器
    psnr_total = 0
    msssim_total = 0
    lpips_total = 0
    count = 0

    with tqdm(data, dynamic_ncols=True, total=500) as pbar:
        for images, _ in pbar:
            count += 1
            # 准备原始图像
            x_0 = ((images + 1.0) / 2.0).squeeze()  # 转换到[0,1]范围
            x_0_np = x_0.permute(1, 2, 0).cpu().numpy() * 255  # (H, W, 3) uint8
            x_0_np = x_0_np.astype(np.uint8)            # (256,512,3)

            # 1. JPEG2000编码（核心步骤1）
            jpeg2000_encoded = jpeg2000_encode(                                       # jpeg2000_encoded 7866
                cv2.cvtColor(x_0_np, cv2.COLOR_RGB2BGR),  # 转为BGR格式编码
                config.jpeg2000_quality
            )
            original_enc_length = len(jpeg2000_encoded)  # 记录原始编码长度（用于后续还原）185609

            # 2. JPEG2000编码数据转比特流  字节*8
            info_bits = jpeg2000_bytes_to_bits(jpeg2000_encoded)        # inof_bits 62928 比特数

            # # 3. LDPC编码（码长64800，核心步骤2）
            # coded_bits, H, G = ldpc_encode(config, info_bits)
            # 3. LDPC编码（分块）
            block_size = config.code_length         # 500
            num_blocks = (len(info_bits) + block_size - 1) // block_size  # 计算总块数 2964
            coded_blocks = []
            H_list, G_list = [], []
            for i in range(num_blocks):
                start = i * block_size
                end = start + block_size
                info_block = info_bits[start:end]
                coded_block, H, G = ldpc_encode_block(config, info_block)
                coded_blocks.append(coded_block)
                H_list.append(H)
                G_list.append(G)
            coded_bits = np.concatenate(coded_blocks)  # 拼接所有编码块 2964000

            # # 4. 通过噪声信道（核心步骤3）    不用过信道 ldpc编解码自带模拟
            # received_bits = channel_transmit(coded_bits, config.snr, config.channel_type)


            # # 5. LDPC解码（核心步骤4）
            # decoded_bits = ldpc_decode(config, coded_bits, H, G)
            #decoded_bits = received_bits
            # 5. LDPC解码（分块）
            decoded_blocks = []
            received_blocks = np.split(coded_bits, num_blocks)  # 按块拆分接收数据
            for i in range(num_blocks):
                decoded_block = ldpc_decode_block(config, received_blocks[i], H_list[i], G_list[i])
                decoded_blocks.append(decoded_block)
            decoded_bits = np.concatenate(decoded_blocks)  # 拼接所有解码块

            # 6. 比特流还原为JPEG2000编码数据
            recovered_encimg = bits_to_jpeg2000_bytes(decoded_bits, original_enc_length)        # 185609


            # 7. JPEG2000解码（核心步骤5）
            try:
                x_0_hat_np = jpeg2000_decode(recovered_encimg)
                # 确保尺寸与原始一致（防止解码尺寸偏差）
                x_0_hat_np = cv2.resize(x_0_hat_np, (x_0_np.shape[1], x_0_np.shape[0]))
            except:
                # 解码失败时用全黑图像替代（容错处理）
                print("解码失败")
                x_0_hat_np = np.zeros_like(x_0_np)

            # 8. 转换为张量用于评估
            x_0_hat = torch.from_numpy(x_0_hat_np).permute(2, 0, 1).float() / 255.0
            x_0_hat = x_0_hat.unsqueeze(0)  # (1, 3, H, W)

            # 9. 计算评估指标
            current_psnr = psnr(x_0_np, x_0_hat_np, data_range=255)
            x_0_tensor = x_0.unsqueeze(0).cuda()
            x_0_hat_tensor = x_0_hat.cuda()
            current_msssim = 1 - CalcuSSIM(x_0_tensor, x_0_hat_tensor).mean().item()  # 值越接近 1，生成图像质量越高
            current_lpips = lpips_util(x_0_tensor, x_0_hat_tensor).item()

            # 累加指标
            psnr_total += current_psnr
            msssim_total += current_msssim
            lpips_total += current_lpips

            # 保存重建图像
            save_path = os.path.join(config.save_path, f"img_{count}_snr_{config.snr}_{config.channel_type}.png")
            save_image(x_0_hat, save_path)

            # 更新进度条
            pbar.set_postfix(ordered_dict={
                "PSNR": f"{current_psnr:.2f}",
                "SSIM": f"{current_msssim:.4f}",
                "LPIPS": f"{current_lpips:.4f}",
                "SNR": config.snr,
                "信道": config.channel_type
            })

    # 计算平均指标
    avg_psnr = psnr_total / count
    avg_ssim = msssim_total / count
    avg_lpips = lpips_total / count

    print(f"\n平均PSNR: {avg_psnr:.2f} dB")
    print(f"平均MS-SSIM: {avg_ssim:.4f}")
    print(f"平均LPIPS: {avg_lpips:.4f}")

    return {
        "avg_psnr": avg_psnr,
        "avg_ssim": avg_ssim,
        "avg_lpips": avg_lpips
    }

#
if __name__ == "__main__":
    config = Config()
    #可调整参数示例
    config.snr = 3
    config.channel_type = "awgn"
    results = evaluate(config)