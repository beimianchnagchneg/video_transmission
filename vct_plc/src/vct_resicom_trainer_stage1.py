import os
import sys
import functools
import tensorflow as tf
import models
from tqdm import tqdm
from video_tensors import TrainingVideo, EvalVideo
import configargparse
from video_data_loader import VideoBatchLoader, TestVideoBatchLoader
from datetime import datetime

logdir = "/home/std8/vct/src/save_models_4/tensorboard_logs/" + datetime.now().strftime("%Y%m%d-%H%M%S")
writer = tf.summary.create_file_writer(logdir)
print("TensorBoard logdir:", logdir)

def train_video(video, model, save_path, step):
    # train_step = tf.function(model.train_step)
    metrics = model.train_step(video)
    return metrics

def real_evaluate(video, model, save_path, step):
    """Evaluate a model on a video."""
    test_metrics = model.evalute_stage_1(video)
    # Save the checkpoint after evaluation
    return test_metrics

def log_selected_metrics(metrics, step):
    """训练日志 + TensorBoard"""
    log_path='/home/std8/vct/src/save_models_4/log_stage1.txt'
    log_str = (
        f"mse: {metrics.scalars['mse']:.4f}, "
        f"psnr: {metrics.scalars['psnr']:.4f}, "
        f"psnr: {metrics.scalars['rd_loss']:.4f}, "
        f"step: {step}\n"
    )
    with open(log_path, "a") as f:
        f.write(log_str)
    # 写入 TensorBoard（训练）
    with writer.as_default():
        tf.summary.scalar("mse_train", metrics.scalars["mse"], step=step)
        tf.summary.scalar("psnr_train", metrics.scalars["psnr"], step=step)
        tf.summary.scalar("rd_loss_train", metrics.scalars["rd_loss"], step=step)

def log_selected_metrics_test(metrics, step):
    """测试日志 + TensorBoard"""
    log_path='/home/std8/vct/src/save_models_4/log_stage1_test.txt'
    log_str = (
        f"mse: {metrics.scalars['mse']:.4f}, "
        f"psnr: {metrics.scalars['psnr']:.4f}, "
        f"psnr: {metrics.scalars['rd_loss']:.4f}, "
        f"step: {step}\n"
    )
    with open(log_path, "a") as f:
        f.write(log_str)
    # 写入 TensorBoard（测试）
    with writer.as_default():
        tf.summary.scalar("mse_test", metrics.scalars["mse"], step=step)
        tf.summary.scalar("psnr_test", metrics.scalars["psnr"], step=step)
        tf.summary.scalar("rd_loss_test", metrics.scalars["rd_loss"], step=step)

def save_single_frame_images(metrics, save_dir, step):
    os.makedirs(save_dir, exist_ok=True)
    image_batch = metrics.images['reconstruction']  # Tensor shape: [1, H, W, C], dtype=tf.uint8
    img = image_batch[0]  # 取出第一张图，shape: [H, W, C]
    img_np = img.numpy()  # 转成 numpy 数组
    filename = os.path.join(save_dir, f"reconstruction_step_{step:05d}.png")
    png_bytes = tf.io.encode_png(img_np)
    tf.io.write_file(filename, png_bytes)
    #print(f"Saved {filename}")

def log_tensorboard_metrics(metrics, step, writer, prefix="train"):
    """Log metrics to TensorBoard."""
    with writer.as_default():
        for key, value in metrics.scalars.items():
            tf.summary.scalar(f"{prefix}/{key}", value, step=step)
        writer.flush()

def parse_args(argv):
    parser = configargparse.ArgumentParser()
    parser.add_argument('--dataset-path', default='/data/Dataset-vimeo/vimeo_septuplet/sequences', help='dataset-path')
    parser.add_argument('--checkpoint', default='/home/std8/vct/src/save_models_4', help='model save path')
    parser.add_argument('--savepath', default='/home/std8/vct/src/save_models_4', help='model save path')
    parser.add_argument('--testimagepath', default='/home/std8/vct/src/save_models_4/stage1_test_result_image', help='test result image save path')
    parser.add_argument('--datatestpath', default='/data/Dataset-vimeo/UVG_for_train', help='test file path')
    args = parser.parse_args(argv)
    return args

def main(argv):
    global config
    config = parse_args(argv)
    EPOCH_SIZE = 11517
    num_epochs = 10
    model_save_point = [10000, 30000, 50000, 100000, 150000, 300000, 450000, 550000, 650000, 750000, 850000, 950000, 1000000]  # 保存点
    model = models.Model()
    model._step = 0
    model.train_step = tf.function(model.train_step)
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        loader_oneframe = VideoBatchLoader(root_folder=config.dataset_path, num_videos_per_batch=8, window_size=1, frame_size=(256, 256))
        with tqdm(total=EPOCH_SIZE*7, desc=f"Training Epoch {epoch + 1}") as pbar:
            try:
                for step_q in range(EPOCH_SIZE):
                    batch_group = loader_oneframe.get_next_batch_group_oneframe()  # list of 7 batches
                    for batch in batch_group:
                        model._step += 1
                        video =  TrainingVideo.make(tf.convert_to_tensor(batch, dtype=tf.uint8))
                        metrics = train_video(video=video, model=model, save_path=config.checkpoint, step=model._step)
                        log_selected_metrics(metrics, model._step)
                        #print(metrics.scalars)
                        pbar.update(1)
                        if model._step % 1000 == 0:
                            model.evaluate = tf.function(model.evaluate)
                            test_loader = TestVideoBatchLoader(root_folder=config.datatestpath, num_videos_per_batch=1)
                            test_video_batch = test_loader.get_next_batch_group_frame_test(video_dir=test_loader.video_dirs[0])
                            print(f"Evaluating at step {model._step}...")
                            for test_batch in test_video_batch:
                                test_video = TrainingVideo.make(tf.convert_to_tensor(test_batch, dtype=tf.uint8))
                                test_metrics = real_evaluate(test_video, model, config.savepath, model._step)
                                log_selected_metrics_test(test_metrics, model._step)
                                save_single_frame_images(test_metrics, config.testimagepath, model._step)
                            if model._step in model_save_point:
                                ckpt_p = model.write_ckpt_ga_gs(config.checkpoint, step=model._step)
                                print(f"Checkpoint saved at {ckpt_p}")
            except StopIteration as e:
                print(f"Epoch {epoch + 1} early stopped: {e}")
                continue  # 跳到下一个 epoch
    print("Training completed.")

if __name__ == '__main__':
    main(sys.argv[1:])





