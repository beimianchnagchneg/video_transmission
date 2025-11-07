import subprocess
import os
import numpy as np
import pyldpc
from pyldpc import make_ldpc, encode, decode

def run_ffmpeg_encode(input_path, output_path, bitrate="2M"):
    """
    使用 FFmpeg 将原始视频压缩为 H.264 (无音频)
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-an",               # 禁止音频
        "-c:v", "libx264",   # 使用H.264编码器
        "-b:v", bitrate,     # 指定视频码率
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
    print(f"[LDPC] 差异比特: {diff} / {len(data_bits)} ({diff/len(data_bits):.6%})")

    decoded_bytes = np.packbits(decoded_bits).tobytes()
    with open(output_path, "wb") as f:
        f.write(decoded_bytes)
    print(f"[LDPC] 已生成解码后比特流: {output_path}")

def h264_ldpc_pipeline(raw_video, work_dir="./tmp", bitrate="2M", snr=5):
    """
    主流程：原视频 -> H.264编码 -> LDPC -> 解码视频
    """
    os.makedirs(work_dir, exist_ok=True)

    h264_video = os.path.join(work_dir, "compressed.mp4")
    bitstream_path = os.path.join(work_dir, "encoded.h264")
    recovered_bitstream = os.path.join(work_dir, "recovered.h264")
    recovered_video = os.path.join(work_dir, "decoded.mp4")

    # Step 1: H.264 编码
    run_ffmpeg_encode(raw_video, h264_video, bitrate)

    # Step 2: 提取码流
    extract_h264_bitstream(h264_video, bitstream_path)

    # Step 3: LDPC 编解码 + 信道
    ldpc_encode_decode(bitstream_path, recovered_bitstream, snr=snr)

    # Step 4: 解码重建视频
    run_ffmpeg_decode(recovered_bitstream, recovered_video)

    print("\n✅ 全流程完成：")
    print(f"H.264 压缩文件: {h264_video}")
    print(f"LDPC 解码后视频: {recovered_video}")

if __name__ == "__main__":
    h264_ldpc_pipeline(
        raw_video="input.mp4",    # 原视频路径
        work_dir="./experiment_h264_ldpc",
        bitrate="2M",
        snr=5
    )
