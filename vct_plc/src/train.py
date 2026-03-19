import os
import sys
import tensorflow as tf
from tqdm import tqdm
from datetime import datetime

# 假设这些是你自己的模块
import compress_models as models
from video_data_loader import TestVideoBatchLoader
from video_tensors import TrainingVideo
import configargparse as argparse
import json
import random


model_save_point = {
    # 早期防御与快速验证
    10000, 50000, 
    # 常规中期记录
    100000, 150000, 
    # 关键观察期（适合观察收敛和调整学习率）
    200000, 230000, 250000, 270000, 300000, 
    # 后期稳定期
    350000, 400000, 450000, 
    # 最终收尾
    500000
}
# ==========================================
# 1. 现代化 tf.data 数据流管道
# ==========================================
def create_vimeo_dataset(root_folder, batch_size=3, window_size=3, frame_size=(256, 256)):
    """基于随机时序裁剪的高性能 Vimeo-90k 加载器"""
    print("[Dataset] Scanning Vimeo-90k directories...")
    video_dirs = []
    subfolders = [f.path for f in os.scandir(root_folder) if f.is_dir()]
    for sub in subfolders:
        video_dirs.extend([f.path for f in os.scandir(sub) if f.is_dir()])
        
    dataset = tf.data.Dataset.from_tensor_slices(video_dirs)
    # 开启无限循环洗牌模式
    dataset = dataset.shuffle(buffer_size=len(video_dirs)).repeat()

    def load_and_crop(dir_path):
        # Vimeo 视频固定 7 帧，随机选择裁剪起点
        max_start = 7 - window_size + 1
        start_idx = tf.random.uniform(shape=[], minval=1, maxval=max_start + 1, dtype=tf.int32)
        frames = []
        for i in range(window_size):
            current_idx = start_idx + i
            file_path = tf.strings.join([dir_path, '/im', tf.strings.as_string(current_idx), '.png'])
            img = tf.image.decode_png(tf.io.read_file(file_path), channels=3)
            img = tf.image.resize(img, frame_size)
            img = tf.cast(img, tf.uint8)
            frames.append(img)
        return tf.stack(frames, axis=0)

    dataset = dataset.map(load_and_crop, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

# 为了测试集，你可以继续用你原来的 TestVideoBatchLoader，因为它不需要算梯度，没关系。
from video_data_loader import TestVideoBatchLoader

# ==========================================
# 2. 日志与可视化模块
# ==========================================
def log_selected_metrics(metrics, step, log_path, writer, stage=1):
    """
    根据不同的训练阶段记录日志和 TensorBoard
    :param stage: 1 表示第一阶段 (I帧/空间自编码器), 2 表示第二阶段 (P帧/时空预测等)
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    scalars = metrics.scalars
    if stage == 1:
        # 第一阶段：根据 metrics_stage_1 提取
        mse = scalars.get('mse', 0.0)
        psnr = scalars.get('psnr', 0.0)
        ssim = scalars.get('ssim', 0.0)
        bpp = scalars.get('bpp', 0.0)
        rd_loss = scalars.get('rd_loss', 0.0)
        log_str = f"Stage 1 | Step: {step:06d} | RD_Loss: {rd_loss:.4f} | MSE: {mse:.4f} | PSNR: {psnr:.4f} | SSIM: {ssim:.4f} | BPP: {bpp:.4f}\n"
        with writer.as_default():
            # 在 TensorBoard 中使用 stage1_train 前缀进行分组
            tf.summary.scalar("stage1_train/rd_loss", rd_loss, step=step)
            tf.summary.scalar("stage1_train/mse", mse, step=step)
            tf.summary.scalar("stage1_train/psnr", psnr, step=step)
            tf.summary.scalar("stage1_train/ssim", ssim, step=step)
            tf.summary.scalar("stage1_train/bpp", bpp, step=step)  
    else:
        # 第二/三阶段：提取 video_avg 前缀的指标
        mse = scalars.get('video_avg/mse', 0.0)
        psnr = scalars.get('video_avg/psnr', 0.0)
        bpp = scalars.get('video_avg/bpp', 0.0)
        log_str = f"Stage {stage} | Step: {step:06d} | MSE: {mse:.4f} | PSNR: {psnr:.4f} | BPP: {bpp:.4f}\n"
        with writer.as_default():
            # 在 TensorBoard 中使用 stage2_train 前缀进行分组
            tf.summary.scalar(f"stage{stage}_train/mse", mse, step=step)
            tf.summary.scalar(f"stage{stage}_train/psnr", psnr, step=step)
            tf.summary.scalar(f"stage{stage}_train/bpp", bpp, step=step)
    # 写入本地 log.txt
    with open(log_path, "a") as f:
        f.write(log_str)

def save_single_frame_images(metrics, save_dir, step, frame_idx=None):
    os.makedirs(save_dir, exist_ok=True)
    if 'reconstruction' in metrics.images:
        image_batch = metrics.images['reconstruction']
        img_np = image_batch[0].numpy()  # 取 batch=1 中的当前帧图像
        # 动态生成文件名，适配 Stage 2/3 的多帧输出
        if frame_idx is not None:
            filename = f"recon_step_{step:06d}_frame_{frame_idx:02d}.png"
        else:
            filename = f"recon_step_{step:06d}.png"
        file_path = os.path.join(save_dir, filename)
        tf.io.write_file(file_path, tf.io.encode_png(img_np))

def run_full_video_evaluation(model, test_loader, step, config, log_path_evaluate, writer):
    """
    在 Stage 3 运行完整视频的评估，按 GOP 统计误差传递并记录全局指标。
    """
    print(f"\n[Evaluate] Running evaluation at step {step}...")
    # 获取一个长视频的所有滑窗/GOP
    random_video_dir = random.choice(test_loader.video_dirs)
    test_video_batches = test_loader.get_next_batch_group_frame_test(random_video_dir)
    # 初始化全局和 GOP 内部位置的统计器
    global_stats = {'mse': 0.0, 'psnr': 0.0, 'bpp': 0.0, 'count': 0}
    gop_pos_stats = {
        0: {'mse': 0.0, 'psnr': 0.0, 'bpp': 0.0, 'count': 0},
        1: {'mse': 0.0, 'psnr': 0.0, 'bpp': 0.0, 'count': 0},
        2: {'mse': 0.0, 'psnr': 0.0, 'bpp': 0.0, 'count': 0}
    }
    global_frame_idx = 0
    # 遍历视频中的所有 GOP
    for gop_idx, test_batch in enumerate(test_video_batches): 
        test_video = TrainingVideo.make(tf.convert_to_tensor(test_batch, dtype=tf.uint8))                    
        # 获取当前 GOP 内的指标 (长度为 3)
        gop_metrics_list = model.evaluate(test_video)
        for pos_in_gop, frame_metrics in enumerate(gop_metrics_list):
            scalars = frame_metrics.scalars
            mse = scalars.get('mse', 0.0)
            psnr = scalars.get('psnr', 0.0)
            bpp = scalars.get('bpp', 0.0)
            # 1. 逐帧明细写入 TXT
            log_str = f"[Eval] Step: {step:06d} | GlobalFrame: {global_frame_idx:04d} | GOP: {gop_idx} Pos: {pos_in_gop} | MSE: {mse:.4f} | PSNR: {psnr:.4f} | BPP: {bpp:.4f}\n"
            with open(log_path_evaluate, "a") as f:
                f.write(log_str)     
            # 累加到 GOP 内部位置统计器
            gop_pos_stats[pos_in_gop]['mse'] += mse
            gop_pos_stats[pos_in_gop]['psnr'] += psnr
            gop_pos_stats[pos_in_gop]['bpp'] += bpp
            gop_pos_stats[pos_in_gop]['count'] += 1 
            # 累加到全局统计器
            global_stats['mse'] += mse
            global_stats['psnr'] += psnr
            global_stats['bpp'] += bpp
            global_stats['count'] += 1
            # 保存图像 (限制只保存前 30 帧，防止占满磁盘)
            if global_frame_idx < 30: 
                save_single_frame_images(frame_metrics, config.testimagepath, step, global_frame_idx)
            global_frame_idx += 1
    # 2. 将聚合后的宏观指标写入 TensorBoard
    with writer.as_default():
        # 写入全局平均指标
        if global_stats['count'] > 0:
            tf.summary.scalar("stage3_eval_global/mse", global_stats['mse'] / global_stats['count'], step=step)
            tf.summary.scalar("stage3_eval_global/psnr", global_stats['psnr'] / global_stats['count'], step=step)
            tf.summary.scalar("stage3_eval_global/bpp", global_stats['bpp'] / global_stats['count'], step=step)
        # 写入 GOP 内部不同位置的平均指标
        for pos in range(3):
            if gop_pos_stats[pos]['count'] > 0:
                avg_psnr = gop_pos_stats[pos]['psnr'] / gop_pos_stats[pos]['count']
                avg_bpp = gop_pos_stats[pos]['bpp'] / gop_pos_stats[pos]['count']
                tf.summary.scalar(f"stage3_eval_gop_pos{pos}/psnr", avg_psnr, step=step)
                tf.summary.scalar(f"stage3_eval_gop_pos{pos}/bpp", avg_bpp, step=step)

# ==========================================
# 3. 参数解析
# ==========================================
def parse_args(argv):
    # 第一步：创建一个基础解析器，只为了提前捕获 --stage 和 --config 参数
    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument('--config', type=str, default='config.json')
    base_parser.add_argument('--stage', type=int, default=1)
    # parse_known_args 会返回提取到的基础参数，以及剩下的其他参数
    base_args, remaining_argv = base_parser.parse_known_args(argv)
    # 第二步：根据捕获到的 stage 读取 JSON 文件中对应的字典
    with open(base_args.config, 'r') as f:
        all_configs = json.load(f)
    stage_key = f"stage_{base_args.stage}"
    if stage_key not in all_configs:
        raise ValueError(f"错误：在 {base_args.config} 中找不到 {stage_key} 的配置")
    stage_config = all_configs[stage_key]
    # 第三步：创建主解析器，定义所有需要的参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=base_args.config)
    parser.add_argument('--stage', type=int, default=base_args.stage)
    parser.add_argument('--dataset-path', type=str)
    parser.add_argument('--checkpoint', type=str)
    parser.add_argument('--savepath', type=str)
    parser.add_argument('--testimagepath', type=str)
    parser.add_argument('--datatestpath', type=str)
    parser.add_argument('--total-steps', type=int)
    # 核心：将 JSON 中对应 stage 的字典设为主解析器的默认值
    parser.set_defaults(**stage_config)
    # 第四步：解析剩余的命令行参数（允许在终端临时覆盖 JSON 里的设定）
    return parser.parse_args(remaining_argv)

# ==========================================
# 4. 主训练循环
# ==========================================
def main(argv):
    config = parse_args(argv)
    
    # 配置 TensorBoard
    logdir = os.path.join(config.savepath, "tensorboard_logs", datetime.now().strftime("%Y%m%d-%H%M%S"))
    writer = tf.summary.create_file_writer(logdir)
    print(f"[*] TensorBoard logdir: {logdir}")
    
    # model init
    model = models.Model(schedules_num_steps = config.total_steps, current_stage = config.stage)
    print(f"[*] Initializing model variables for Stage {config.stage}...")
    # 无论哪个阶段，Stage 1 的基建（GA, GS, Hyperprior）必须有
    model.initialize_stage_1_variables()
    # 只有进入 2 或 3 阶段，才需要建出时序组件
    if config.stage >= 2:
        model.initialize_video_pipeline()

    # 根据 Stage 加载预训练权重并冻结参数
    if config.stage == 2:
        model.load_ckpt_compress(config.checkpoint, stage_to_load=1)
        model._analysis_image.trainable = False
        model._synthesis_image.trainable = False
        print("[*] Stage 2: GA and GS are frozen.")
    elif config.stage == 3:
        # 如果是 Stage 3，加载前两阶段的权重
        model.load_ckpt_compress(config.checkpoint, stage_to_load=1)
        model.load_ckpt_compress(config.checkpoint, stage_to_load=2)
        model._analysis_image.trainable = True
        model._synthesis_image.trainable = True
        print("[*] Stage 3: Joint fine-tuning enabled.")

    # 静态图加速：只编译一次
    print("[*] Compiling train_step to static graph...")
    model.train_step = tf.function(model.train_step)

    # ================= 数据就绪 =================
    # 动态决定窗口大小
    current_window_size = 1 if config.stage == 1 else 3
    train_dataset = create_vimeo_dataset(
        config.dataset_path, 
        batch_size=8,
        window_size=current_window_size
    )
    
    # 测试数据加载 (使用你原本的逻辑)
    test_loader = TestVideoBatchLoader(
        root_folder=config.datatestpath, 
        num_videos_per_batch=1, 
        window_size=3, 
        frame_size=(1920, 1024)
    )

    save_points = sorted(list(model_save_point))
    log_path_train = os.path.join(config.savepath, f"log_stage{config.stage}_train.txt")
    log_path_evaluate = os.path.join(config.savepath, f"log_stage{config.stage}_evaluate.txt")
    
    print(f"[*] Starting training for {config.total_steps} steps...")
    
    # 使用 zip 结合 range 和 dataset，精确控制跑到第几步停止
    with tqdm(total=config.total_steps, desc=f"Stage {config.stage} Training") as pbar:
        for step, batch_numpy in zip(range(1, config.total_steps + 1), train_dataset):
            # 1. 组装数据并训练
            video = TrainingVideo.make(batch_numpy)
            metrics = model.train_step(video)
            # 2. 记录日志 (每步或每 100 步写一次 txt，看你需求)
            log_selected_metrics(metrics, step, log_path_train, writer, stage=config.stage)
            pbar.update(1)
            # 3. 定期评估 (极其严谨：仅在完全体 Stage 3 才执行)
            if config.stage == 3 and step % 10000 == 0:
                run_full_video_evaluation(model=model, test_loader=test_loader, step=step,
                    config=config, log_path_evaluate=log_path_evaluate, writer=writer)
            # 4. 定期保存 (到达指定步数)
            if save_points and step >= save_points[0]:
                ckpt_p = model.write_ckpt_compress(config.checkpoint, step=step, stage=config.stage)
                print(f"\n[Save] Checkpoint saved at {ckpt_p['compress']}")
    print("[*] Training completed successfully.")

if __name__ == '__main__':
    main(sys.argv[1:])