import subprocess
import os
import numpy as np
import pyldpc
from pyldpc import make_ldpc, encode, decode

def get_framerate_from_filename(filename):
    """
    尝试从文件名中提取帧率，例如：
    "Kimono1_1920x1080_24.yuv" -> 24
    """
    match = re.search(r'_(\d+)\.(yuv|mp4|avi|mov)$', filename)
    if match:
        return int(match.group(1))
    return 50  # 默认帧率，如果没匹配上

def run_ffmpeg_encode(input_path, output_path, bitrate="2M"):
    """
    使用 FFmpeg 将原始视频压缩为 H.264 (无音频)
    支持 .mp4 / .yuv 输入
    """
    cmd = ["ffmpeg", "-y"]
    if input_path.endswith(".yuv"):
        framerate = get_framerate_from_filename(os.path.basename(input_path))
        print(f"[INFO] 检测到帧率: {framerate} fps")
        # 手动指定参数（你的视频是 1920x1080, 50fps, yuv420p）
        cmd += [
            "-f", "rawvideo",
            "-pixel_format", "yuv420p",
            "-video_size", "1920x1080",
            "-framerate", str(framerate)",
            "-i", input_path
        ]
    else:
        # 普通视频直接读取
        cmd += ["-i", input_path]

    cmd += [
        "-an",
        "-c:v", "libx264",
        "-b:v", bitrate,
        "-pix_fmt", "yuv420p",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"[FFmpeg] 已编码视频: {output_path}")

def run_ffmpeg_decode(input_path, output_path):
    """
    使用 FFmpeg 将解码后的 H.264 比特流重建为视频
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-c:v", "copy",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"[FFmpeg] 已生成解码视频: {output_path}")

def extract_h264_bitstream(input_path, output_path):
    """
    从 MP4 中提取原始 H.264 比特流 (.h264)
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-an", "-c:v", "copy", "-bsf:v", "h264_mp4toannexb",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"[FFmpeg] 已提取 H.264 比特流: {output_path}")

def ldpc_encode_decode(input_path, output_path, snr=5):
    """
    对 H.264 比特流执行 LDPC 编解码模拟信道传输
    """
    with open(input_path, "rb") as f:
        video_bytes = f.read()
    data_bits = np.unpackbits(np.frombuffer(video_bytes, dtype=np.uint8))
    print(f"[LDPC] 输入比特长度: {len(data_bits)}")
    n = 1000  # 码长
    d_v, d_c = 2, 4
    H, G = make_ldpc(n, d_v, d_c, systematic=True, sparse=True)
    k = G.shape[1]
    encoded_blocks = []
    for i in range(0, len(data_bits), k):
        block = data_bits[i:i + k]
        if len(block) < k:
            block = np.pad(block, (0, k - len(block)), 'constant')
        encoded = encode(G, block, snr=snr)
        encoded_blocks.append(encoded)
    # 模拟信道噪声
    noisy_blocks = []
    for block in encoded_blocks:
        noise = np.random.randn(len(block)) * 10 ** (-snr / 20)
        noisy_blocks.append(block + noise)
    # 解码
    decoded_bits = []
    for noisy in noisy_blocks:
        decoded = decode(H, noisy, snr=snr, maxiter=100)
        decoded_bits.extend(decoded[:k])
    decoded_bits = np.array(decoded_bits[:len(data_bits)], dtype=np.uint8)
    diff = np.sum(data_bits != decoded_bits)
    ber = diff / len(data_bits)
    print(f"[LDPC] 差异比特: {diff} / {len(data_bits)} ({diff/len(data_bits):.6%})")
    decoded_bytes = np.packbits(decoded_bits).tobytes()
    with open(output_path, "wb") as f:
        f.write(decoded_bytes)
    print(f"[LDPC] 已生成解码后比特流: {output_path}")
    return ber

def baseline_channel_transmission(input_path, output_path, snr=5):
    """
    不加 LDPC，仅模拟信道噪声对 H.264 比特流的影响
    """
    with open(input_path, "rb") as f:
        video_bytes = f.read()
    data_bits = np.unpackbits(np.frombuffer(video_bytes, dtype=np.uint8))
    print(f"[Baseline] 输入比特长度: {len(data_bits)}")
    # 将比特映射为 BPSK 符号（0→+1, 1→-1）
    symbols = 1 - 2 * data_bits
    # 添加高斯白噪声（根据 SNR 计算噪声标准差）
    noise_std = 10 ** (-snr / 20)
    noise = np.random.randn(len(symbols)) * noise_std
    noisy_symbols = symbols + noise
    # 硬判决恢复比特
    recovered_bits = (noisy_symbols < 0).astype(np.uint8)
    # 统计错误比特
    diff = np.sum(recovered_bits != data_bits)
    ber = diff / len(data_bits)
    print(f"[Baseline] 差异比特: {diff} / {len(data_bits)} ({ber:.6%})")
    # 保存恢复后比特流
    recovered_bytes = np.packbits(recovered_bits).tobytes()
    with open(output_path, "wb") as f:
        f.write(recovered_bytes)
    print(f"[Baseline] 已生成信道传输后比特流: {output_path}")
    return ber


def h264_ldpc_pipeline(raw_video, work_dir="./tmp", bitrate="2M", snr=5, with_ldpc):
    """
    主流程：原视频 -> H.264编码 -> LDPC -> 解码视频
    """
    """单视频处理流程"""
    os.makedirs(work_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(raw_video))[0]
    h264_video = os.path.join(work_dir, f"{name}_compressed.mp4")
    bitstream_path = os.path.join(work_dir, f"{name}_encoded.h264")
    recovered_bitstream = os.path.join(work_dir, f"{name}_recovered.h264")
    recovered_video = os.path.join(work_dir, f"{name}_decoded.mp4")
    # Step 1: H.264 编码
    run_ffmpeg_encode(raw_video, h264_video, bitrate)
    # Step 2: 提取码流
    extract_h264_bitstream(h264_video, bitstream_path)
    # Step 3: LDPC 编解码 + 信道
    if(with_ldpc):
        ber = ldpc_encode_decode(bitstream_path, recovered_bitstream, snr=snr)
    else:
        ber = baseline_channel_transmission(bitstream_path, recovered_bitstream, snr=snr)
    # Step 4: 解码重建视频
    run_ffmpeg_decode(recovered_bitstream, recovered_video)
    print("\n✅ 全流程完成：")
    print(f"H.264 压缩文件: {h264_video}")
    print(f"LDPC 解码后视频: {recovered_video}")
    return name, ber

def process_video_folder(video_dir, work_dir="./experiment_h264_ldpc", bitrate="2M", snr=5, with_ldpc=True):
    """批量处理文件夹中的多个视频"""
    os.makedirs(work_dir, exist_ok=True)
    results = []
    for filename in os.listdir(video_dir):
        if filename.lower().endswith((".mp4", ".yuv", ".avi", ".mov")):
            video_path = os.path.join(video_dir, filename)
            print(f"\n🎬 正在处理: {filename}")
            name, ber = h264_ldpc_pipeline(video_path, work_dir, bitrate, snr, with_ldpc)
            results.append((name, ber))
    if not results:
        print("⚠️ 未发现视频文件。")
        return
    avg_ber = np.mean([ber for _, ber in results])
    print(f"\n📊 平均 BER = {avg_ber:.6%}")
    result_txt = os.path.join(work_dir, "ber_results.txt")
    with open(result_txt, "w", encoding="utf-8") as f:
        for name, ber in results:
            f.write(f"{name}: {ber:.6%}\n")
        f.write(f"\n平均 BER: {avg_ber:.6%}\n")
    print(f"✅ 结果已保存到 {result_txt}")

if __name__ == "__main__":
    bitrates = ["0.5M", "1M", "2M", "4M", "8M"]
    process_video_folder(
        video_dir="./input_videos",       # 存放原始视频的文件夹
        work_dir="./experiment_h264_ldpc",# 输出目录
        bitrate="2M",
        snr=5,
        with_ldpc=False                    # True=带LDPC，False=不带
    )   在我的这个框架上架 
