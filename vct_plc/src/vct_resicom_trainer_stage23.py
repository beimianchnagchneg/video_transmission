import os
import sys
import tensorflow as tf
import models
from tqdm import tqdm
from video_tensors import TrainingVideo
import configargparse
from video_data_loader import VideoBatchLoader, TestVideoBatchLoader
from datetime import datetime

logdir = "/home/std8/vct/src/save_models_4/tensorboard_logs_stage_3_0.01/" + datetime.now().strftime("%Y%m%d-%H%M%S")
writer = tf.summary.create_file_writer(logdir)
print("TensorBoard logdir:", logdir)

def train_video(video, model, save_path, step):
    # train_step = tf.function(model.train_step)
    metrics = model.train_step(video)
    return metrics

def real_evaluate(video, model, save_path, step): 
    """Evaluate a model on a video."""
    test_metrics = model.evaluate(video)
    return test_metrics[-1]

def log_selected_metrics(metrics, step):
    log_path="/home/std8/vct/src/save_models_4/log_0.01_train.txt"

    log_dir = os.path.dirname(log_path)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_str = (
        f"video_avg/mse: {metrics.scalars['video_avg/mse']:.4f}, "
        f"video_avg/psnr: {metrics.scalars['video_avg/psnr']:.4f}, "
        f"video_avg/bpp: {metrics.scalars['video_avg/bpp']:.4f}, "
        f"video_avg/mse: {metrics.scalars['video_avg/mse_plc']:.4f}, "
        f"video_avg/psnr_plc: {metrics.scalars['video_avg/psnr_plc']:.4f}, "
        f"step: {step}\n"
    )
    #print(log_str.strip())  # 打印到控
    with open(log_path, "a") as f:
        f.write(log_str)

    with writer.as_default():
        tf.summary.scalar("mse_train", metrics.scalars["video_avg/mse"], step=step)
        tf.summary.scalar("psnr_train", metrics.scalars["video_avg/psnr"], step=step)
        tf.summary.scalar("bpp_train", metrics.scalars["video_avg/bpp"], step=step)
        tf.summary.scalar("mse_plc_train", metrics.scalars["video_avg/mse_plc"], step=step)
        tf.summary.scalar("psnr_plc_train", metrics.scalars["video_avg/psnr_plc"], step=step)

def log_selected_metrics_test(metrics, step):
    log_path="/home/std8/vct/src/save_models_4/log_0.01_test.txt"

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

    with writer.as_default():
        tf.summary.scalar("mse_test", metrics.scalars["last_frame/mse"], step=step)
        tf.summary.scalar("bpp_test", metrics.scalars["last_frame/bpp"], step=step)
        tf.summary.scalar("psnr_test", metrics.scalars["last_frame/psnr"], step=step)
        tf.summary.scalar("mse_plc_test", metrics.scalars["last_frame/mse_plc"], step=step)
        tf.summary.scalar("psnr_plc_test", metrics.scalars["last_frame/psnr_plc"], step=step)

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
        
def parse_args(argv):
    parser = configargparse.ArgumentParser()
    parser.add_argument('--dataset-path', default='/data/Dataset-vimeo/vimeo_septuplet/sequences', help='dataset-path')
    parser.add_argument('--checkpoint', default='/home/std8/vct/src/save_models_4', help='model save path')
    parser.add_argument('--savepath', default='/home/std8/vct/src/save_models_4', help='model save path')
    parser.add_argument('--testimagepath', default='/home/std8/vct/src/save_models_4/test_vct_result_image', help='test result image save path')
    parser.add_argument('--datatestpath', default='/data/Dataset-vimeo/UVG_for_train', help='test file path')
    args = parser.parse_args(argv)
    return args

def main(argv):
    global config
    config = parse_args(argv)
    EPOCH_SIZE = 0
    num_epochs = 2
    model_save_point = [100000, 150000, 200000, 230000, 250000, 270000, 300000, 350000, 450000]  # 保存点
    # 实例化模型
    model = models.Model()
    model._step = 0
    # 将train_step编译为tf.function，只做一次
    model.train_step = tf.function(model.train_step)
    model.initialize_stage_2_variables()
    # model.load_ckpt_stage_1(config.checkpoint)
    model.load_ckpt(config.checkpoint)
    EPOCH_SIZE = 30500
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        loader = VideoBatchLoader(root_folder=config.dataset_path, num_videos_per_batch=3, window_size=3, frame_size=(256, 256))
        with tqdm(total=EPOCH_SIZE*5, desc=f"Training Epoch {epoch + 1}") as pbar:
            try:
                for step_q in range(EPOCH_SIZE):
                    batch_group = loader.get_next_batch_group()
                    for batch in batch_group:
                        model._step += 1
                        # batch shape: (3, 3, 256, 256, 3)
                        #print(type(batch), batch.shape)
                        video =  TrainingVideo.make(tf.convert_to_tensor(batch, dtype=tf.uint8))
                        #print(type(video.rgb), video.batch_size, video.num_frames, video.spatial_shape)
                        metrics = train_video(video=video, model=model, save_path=config.checkpoint, step=model._step)
                        log_selected_metrics(metrics, model._step)
                        # print(metrics.scalars)
                        pbar.update(1)
                        if model._step % 10000 == 0:
                            #model.evaluate = tf.function(model.evaluate)
                            test_loader = TestVideoBatchLoader(root_folder=config.datatestpath, num_videos_per_batch=1, window_size=3, frame_size=(1920, 1024))
                            test_video_batch = test_loader.get_next_batch_group_frames()
                            for test_batch in test_video_batch:    #48个滑窗
                                test_video = TrainingVideo.make(tf.convert_to_tensor(test_batch, dtype=tf.uint8))
                                test_metrics = real_evaluate(test_video, model, config.savepath, model._step)
                                #print(type(test_metrics), test_metrics.scalars)
                                log_selected_metrics_test(test_metrics, model._step)
                                save_single_frame_images(test_metrics, config.testimagepath, model._step)
                            if model._step in model_save_point:
                                ckpt_p = model.write_ckpt(config.checkpoint, step=model._step)
                                #ckpt_p1 = model.write_ckpt_stage_1(config.checkpoint, step=model._step)
                                print(f"Checkpoint saved at {ckpt_p}")
            except StopIteration as e:
                print(f"Epoch {epoch + 1} early stopped: {e}")
                continue  # 跳到下一个 epoch
    print("Training completed.")

if __name__ == '__main__':
    main(sys.argv[1:])





