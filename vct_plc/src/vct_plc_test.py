import os
import sys
import functools
import tensorflow as tf
import models
from tqdm import tqdm
from video_tensors import TrainingVideo
import configargparse
from video_data_loader import TestVideoBatchLoader

def real_evaluate(video, model, save_path, step): 
    """Evaluate a model on a video."""
    test_metrics = model.evaluate(video)
    return test_metrics[-1]

def log_selected_metrics_test(metrics, save_dir, step):
    os.makedirs(save_dir, exist_ok=True)  # 创建目录（若已存在则跳过）
    log_path = os.path.join(save_dir, "test_log.txt")

    log_dir = os.path.dirname(log_path)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_str = (
        f"mse: {metrics.scalars['last_frame/mse']:.4f}, "
        f"original_bpp: {metrics.scalars['last_frame/original_bpp']:.4f}, "
        f"bpp: {metrics.scalars['last_frame/bpp']:.4f}, "
        f"psnr: {metrics.scalars['last_frame/psnr']:.4f}, "
        f"mse_plc {metrics.scalars['last_frame/mse_plc']:.4f}, "
        f"psnr_plc: {metrics.scalars['last_frame/psnr_plc']:.4f}, "
        f"packet_loss: {metrics.scalars['last_frame/packet_loss']:.4f}, "
        f"step: {step}\n"
    )
    #print(log_str.strip())  # 打印到控制台
    with open(log_path, "a") as f:
        f.write(log_str)

def save_single_frame_images(metrics, save_dir, step, frame_num):
    save_dir = os.path.join(save_dir, f"image_result_video_{step:02d}")
    os.makedirs(save_dir, exist_ok=True)
    for key in ['reconstruction_plc']:
    #for key in ['reconstruction']:
        if key not in metrics.images:
            print(f"Warning: '{key}' not found in metrics.images")
            continue
        image_batch = metrics.images[key]  # Tensor shape: [1, H, W, C], dtype=tf.uint8
        #print(type(image_batch), image_batch.shape)
        img = image_batch[0]  # 取出第一张图，shape: [H, W, C]
        img_np = img.numpy()  # 转成 numpy 数组
        filename = os.path.join(save_dir, f"{key}_step_{frame_num:05d}.png")
        png_bytes = tf.io.encode_png(img_np)
        tf.io.write_file(filename, png_bytes)
        #print(f"Saved {filename}")

def parse_args(argv):
    parser = configargparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='/home/std8/vct/src/save_models_4', help='model save path')
    parser.add_argument('--savepath', default='/home/std8/vct/src/save_models_4', help='model save path')
    parser.add_argument('--testresultpath', default='/data/visual_display_ClassB/video_display_lembda', help='test result save path')
    parser.add_argument('--datatestpath', default='/data/ClassB', help='test file path')
    args = parser.parse_args(argv)
    return args

def main(argv, main_str, plc_str, lembda):
    global config
    config = parse_args(argv)
    packet_loss_list = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2]  # 丢包概率
    # packet_loss_list = [0.5]  # 丢包概率
    test_result_path = f"{config.testresultpath}_{lembda}"
    os.makedirs(test_result_path, exist_ok=True)
    # 外层循环加进度条：不同丢包率
    for packet_loss_test in tqdm(packet_loss_list, desc=f"Testing λ={lembda}", position=0):
        cnt_num = mse = psnr = bpp = original_bpp = mse_plc = psnr_plc = 0
        # 实例化模型
        model = models.Model(packet_loss_test=packet_loss_test)
        model._step = 0
        model.initialize_stage_2_variables()
        model.load_ckpt(config.checkpoint, main_str=main_str, plc_str=plc_str)
        test_loader = TestVideoBatchLoader(
            root_folder=config.datatestpath,
            num_videos_per_batch=1,
            window_size=3,
            frame_size=(1920, 1024)
        )
        # 视频目录进度条
        for video_dir in tqdm(test_loader.video_dirs, desc=f"PacketLoss={packet_loss_test:.2f}", leave=False, position=1):
            model._step += 1
            frame_num = 0
            test_video_batch = test_loader.get_next_batch_group_frame_test(video_dir=video_dir)
            # 滑窗帧进度条
            for test_batch in tqdm(test_video_batch, desc="Sliding Windows", leave=False, position=2):
                cnt_num += 1
                frame_num += 1
                test_video = TrainingVideo.make(tf.convert_to_tensor(test_batch, dtype=tf.uint8))
                test_metrics = real_evaluate(test_video, model, config.savepath, model._step)
                test_result_path_pl = os.path.join(test_result_path, f"result_packet_loss_{packet_loss_test:.2f}")
                log_selected_metrics_test(test_metrics, test_result_path_pl, model._step)
                save_single_frame_images(test_metrics, test_result_path_pl, model._step, frame_num)
                # frame_num += 1
                mse += test_metrics.scalars['last_frame/mse']
                psnr += test_metrics.scalars['last_frame/psnr']
                bpp += test_metrics.scalars['last_frame/bpp']
                original_bpp += test_metrics.scalars['last_frame/original_bpp']
                mse_plc += test_metrics.scalars['last_frame/mse_plc']
                psnr_plc += test_metrics.scalars['last_frame/psnr_plc']
        # 平均结果统计
        avg_mse = mse / cnt_num
        avg_psnr = psnr / cnt_num
        avg_bpp = bpp / cnt_num
        avg_original_bpp = original_bpp / cnt_num
        avg_mse_plc = mse_plc / cnt_num
        avg_psnr_plc = psnr_plc / cnt_num
        # 输出并记录
        log_str = (
            f"packet_loss: {packet_loss_test:.4f}, "
            f"Average MSE: {avg_mse:.4f}, PSNR: {avg_psnr:.4f}, "
            f"ORIGINAL_BPP: {avg_original_bpp:.4f}, BPP: {avg_bpp:.4f}, "
            f"MSE PLC: {avg_mse_plc:.4f}, PSNR PLC: {avg_psnr_plc:.4f}\n"
        )
        with open(os.path.join(test_result_path, "av_metrics.txt"), "a") as f:
            f.write(log_str)
        tqdm.write(f"✅ {main_str} | packet_loss={packet_loss_test:.4f} done")
    print("All packet loss tests completed.\n")


if __name__ == '__main__':
    pairs = [
        # {"main": "main_0.0025_300000", "plc": "plc_0.0025_300000", "lembda": 0.0025},
        # {"main": "main_0.005_300000", "plc": "plc_0.005_300000", "lembda": 0.005},
        # {"main": "main_0.01_300000", "plc": "plc_0.01_300000", "lembda": 0.01},
        {"main": "main_0.02_300000", "plc": "plc_0.02_300000", "lembda": 0.02},
        {"main": "main_0.04_230000", "plc": "plc_0.04_230000", "lembda": 0.0025},
    ]
    argv = sys.argv[1:]
    for pair in tqdm(pairs, desc="λ Test Groups", position=0):
        main_name = pair["main"]
        plc_name = pair["plc"]
        lembda = pair["lembda"]
        tqdm.write(f"🚀 Processing: {main_name}, {plc_name}")
        main(argv=argv, main_str=main_name, plc_str=plc_name, lembda=lembda)



