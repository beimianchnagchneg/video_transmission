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

def log_selected_metrics_test(metrics, step):
    log_path="/home/std8/vct/src/evalute_result/test_log_0.01.txt"

    log_dir = os.path.dirname(log_path)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_str = (
        f"mse: {metrics.scalars['last_frame/mse']:.4f}, "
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

def save_single_frame_images(metrics, save_dir, step):
    os.makedirs(save_dir, exist_ok=True)
    for key in ['reconstruction', 'reconstruction_plc']:
    #for key in ['reconstruction']:
        if key not in metrics.images:
            print(f"Warning: '{key}' not found in metrics.images")
            continue
        image_batch = metrics.images[key]  # Tensor shape: [1, H, W, C], dtype=tf.uint8
        #print(type(image_batch), image_batch.shape)
        img = image_batch[0]  # 取出第一张图，shape: [H, W, C]
        img_np = img.numpy()  # 转成 numpy 数组
        filename = os.path.join(save_dir, f"{key}_step_{step:05d}.png")
        png_bytes = tf.io.encode_png(img_np)
        tf.io.write_file(filename, png_bytes)
        #print(f"Saved {filename}")

def parse_args(argv):
    parser = configargparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='/home/std8/vct/src/save_models_4', help='model save path')
    parser.add_argument('--savepath', default='/home/std8/vct/src/save_models_4', help='model save path')
    parser.add_argument('--testimagepath', default='/home/std8/vct/src/evalute_result/test_result_360_0.0025', help='test result image save path')
    parser.add_argument('--testlogpath', default='/home/std8/vct/src/evalute_result', help='test result log save path')
    parser.add_argument('--datatestpath', default='/data/Dataset-vimeo/UVG_for_train', help='test file path')
    args = parser.parse_args(argv)
    return args

def main(argv):
    global config
    config = parse_args(argv)
    #average metrics record
    cnt_num = 0
    mse = 0
    psnr = 0
    bpp = 0
    mse_plc = 0
    psnr_plc = 0
    # 实例化模型
    model = models.Model()
    model._step = 0
    # Initialize and load checkpoints
    model.initialize_stage_2_variables()
    model.load_ckpt(config.checkpoint)
    test_loader = TestVideoBatchLoader(root_folder=config.datatestpath, num_videos_per_batch=1, window_size=3, frame_size=(1920, 1024))
    for video_dir in test_loader.video_dirs:
        print(f"Processing video directory: {video_dir}")
        model._step += 1
        # Get the next batch group frame for the test video
        test_video_batch = test_loader.get_next_batch_group_frame_test(video_dir=video_dir)
        for test_batch in test_video_batch:    #48个滑窗
            cnt_num += 1
            test_video = TrainingVideo.make(tf.convert_to_tensor(test_batch, dtype=tf.uint8))
            test_metrics = real_evaluate(test_video, model, config.savepath, model._step)
            #print(type(test_metrics), test_metrics.scalars)
            log_selected_metrics_test(test_metrics, model._step)
            save_single_frame_images(test_metrics, config.testimagepath, model._step)
            mse += test_metrics.scalars['last_frame/mse']
            psnr += test_metrics.scalars['last_frame/psnr']
            bpp += test_metrics.scalars['last_frame/bpp']
            mse_plc += test_metrics.scalars['last_frame/mse_plc']
            psnr_plc += test_metrics.scalars['last_frame/psnr_plc']
    avg_mse = mse / cnt_num
    avg_psnr = psnr / cnt_num
    avg_bpp = bpp / cnt_num
    avg_mse_plc = mse_plc / cnt_num
    avg_psnr_plc = psnr_plc / cnt_num
    print(f"packet_loss: 50%, Average MSE: {avg_mse:.4f}, PSNR: {avg_psnr:.4f}, BPP: {avg_bpp:.4f}, MSE PLC: {avg_mse_plc:.4f}, PSNR PLC: {avg_psnr_plc:.4f}")
    log_str = (
        f"packet_loss: 50%,"
        f"Average MSE: {avg_mse:.4f}, PSNR: {avg_psnr:.4f}, BPP: {avg_bpp:.4f}, "
        f"MSE PLC: {avg_mse_plc:.4f}, PSNR PLC: {avg_psnr_plc:.4f}\n"
    )
    with open(os.path.join(config.testlogpath, "av_metrics.txt"), "a") as f:
        f.write(log_str + "\n")
    print("Average metrics saved to av_metrics.txt")
    print("Test completed.")

if __name__ == '__main__':
    main(sys.argv[1:])




