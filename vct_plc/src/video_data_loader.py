import os
import random
import cv2
import numpy as np
from video_tensors import TrainingVideo, EvalVideo
import tensorflow as tf

class VideoBatchLoader:
    def __init__(self, root_folder, num_videos_per_batch=3, window_size=3, frame_size=(256, 256)):
        self.root_folder = root_folder
        self.num_videos_per_batch = num_videos_per_batch
        self.window_size = window_size
        self.frame_size = frame_size

        self.subfolders = sorted([
            os.path.join(root_folder, d) for d in os.listdir(root_folder)
            if os.path.isdir(os.path.join(root_folder, d))
        ])
        self.subfolder_used = set()
        self.current_subfolder = None
        self.video_dirs = []
        self.used_video_indices = set()

    def _load_video_frames(self, video_dir, start_idx):
        frame_paths = sorted(os.listdir(video_dir))
        selected = frame_paths[start_idx:start_idx + self.window_size]
        frames = []
        for fname in selected:
            fpath = os.path.join(video_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                raise RuntimeError(f"Failed to read {fpath}")
            img = cv2.resize(img, self.frame_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img)
        return np.stack(frames, axis=0)  # (3, H, W, C)

    def _load_new_subfolder(self):
        remaining = list(set(self.subfolders) - self.subfolder_used)
        if not remaining:
            raise StopIteration("All folders used.")
        self.current_subfolder = random.choice(remaining)
        self.subfolder_used.add(self.current_subfolder)
        self.video_dirs = sorted([
            os.path.join(self.current_subfolder, d)
            for d in os.listdir(self.current_subfolder)
            if os.path.isdir(os.path.join(self.current_subfolder, d))
        ])
        self.used_video_indices = set()

    def _get_next_video_indices(self):
        remaining = list(set(range(len(self.video_dirs))) - self.used_video_indices)
        if len(remaining) < self.num_videos_per_batch:
            return None
        selected = random.sample(remaining, self.num_videos_per_batch)
        self.used_video_indices.update(selected)
        return selected

    def get_next_batch_group(self):
        if self.current_subfolder is None or len(set(range(len(self.video_dirs))) - self.used_video_indices) < self.num_videos_per_batch:
            self._load_new_subfolder()

        video_indices = self._get_next_video_indices()
        if video_indices is None:
            return self.get_next_batch_group()  # 加载下一个文件夹继续

        batch_group = []  # 共 5 个滑窗
        for slide_idx in range(5):
            batch = []
            for idx in video_indices:
                frames = self._load_video_frames(self.video_dirs[idx], slide_idx)
                batch.append(frames)
            batch_array = np.stack(batch, axis=0)  # (8, 3, H, W, C)
            batch_group.append(batch_array)
        return batch_group  # List of 5 arrays (每个是 8, 3, H, W, C)
    
    def get_next_batch_group_oneframe(self):
        if self.current_subfolder is None or len(set(range(len(self.video_dirs))) - self.used_video_indices) < self.num_videos_per_batch:
            self._load_new_subfolder()

        video_indices = self._get_next_video_indices()
        if video_indices is None:
            return self.get_next_batch_group()  # 加载下一个文件夹继续

        batch_group = []  # 共 7 个滑窗
        for slide_idx in range(7):
            batch = []
            for idx in video_indices:
                frames = self._load_video_frames(self.video_dirs[idx], slide_idx)
                batch.append(frames)
            batch_array = np.stack(batch, axis=0)  # (8, 3, H, W, C)
            batch_group.append(batch_array)
        return batch_group  # List of 5 arrays (每个是 8, 3, H, W, C)

class TestVideoBatchLoader:
    def __init__(self, root_folder, num_videos_per_batch=1, window_size=1, frame_size=(1920, 1024)):
        self.root_folder = root_folder
        self.num_videos_per_batch = num_videos_per_batch
        self.window_size = window_size
        self.frame_size = frame_size

        self.video_dirs = sorted([
            os.path.join(root_folder, d) for d in os.listdir(root_folder)
            if os.path.isdir(os.path.join(root_folder, d))
        ])
        self.used_video_indices = set()

    def _load_video_frames(self, video_dir, start_idx):
        frame_paths = sorted(os.listdir(video_dir))
        selected = frame_paths[start_idx:start_idx + self.window_size]
        frames = []
        for fname in selected:
            fpath = os.path.join(video_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                raise RuntimeError(f"Failed to read {fpath}")
            img = cv2.resize(img, self.frame_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img)
        return np.stack(frames, axis=0)  # (3, H, W, C)
    
    def _get_next_video_indices(self):
        remaining = list(set(range(len(self.video_dirs))) - self.used_video_indices)
        if len(remaining) < self.num_videos_per_batch:
            return None
        selected = random.sample(remaining, self.num_videos_per_batch)
        self.used_video_indices.update(selected)
        return selected
    
    def get_next_batch_group(self):
        video_indices = self._get_next_video_indices()
        if video_indices is None:
            raise StopIteration("All folders used.")
        batch_group = []  # 共50个滑窗
        for slide_idx in range(50):
            batch = []
            for idx in video_indices:
                frames = self._load_video_frames(self.video_dirs[idx], slide_idx)
                batch.append(frames)
            batch_array = np.stack(batch, axis=0)  # (1, 1, H, W, C)
            batch_group.append(batch_array)
        return batch_group  # List of 50 arrays (每个是 1, 1, H, W, C)
    
    def get_next_batch_group_frames(self):
        video_indices = self._get_next_video_indices()
        if video_indices is None:
            raise StopIteration("All folders used.")
        batch_group = []  # 共48个滑窗
        for slide_idx in range(48):
            batch = []
            for idx in video_indices:
                frames = self._load_video_frames(self.video_dirs[idx], slide_idx)
                batch.append(frames)
            batch_array = np.stack(batch, axis=0)  # (1, 3, H, W, C)
            batch_group.append(batch_array)
        return batch_group  # List of 48 arrays (每个是 1, 3, H, W, C)
    
    def get_next_batch_group_frame_test(self, video_dir):
        batch_group = []  # 共48个滑窗
        for slide_idx in range(298):
            batch = []
            frames = self._load_video_frames(video_dir, slide_idx)
            batch.append(frames)
            batch_array = np.stack(batch, axis=0)  # (1, 3, H, W, C)
            batch_group.append(batch_array)
        return batch_group
            

    




import matplotlib.pyplot as plt

if __name__ == "__main__":
    root_path = '/data/Dataset-vimeo/vimeo_septuplet/sequences'
    root_path_test = '/data/Dataset-vimeo/UVG_for_train'
    loader = TestVideoBatchLoader(root_folder=root_path_test, num_videos_per_batch=1, window_size=3, frame_size=(1920, 1072))
    print(loader.video_dirs)
    #batch_group = loader.get_next_batch_group_frames()
    batch_group = loader.get_next_batch_group_frame_test(loader.video_dirs[0])
    print("first video dir:", loader.video_dirs[0], loader.video_dirs[3], loader.video_dirs[6]) 
    print("Batch group shape:", len(batch_group), "batches")
    batch = batch_group[0]  # shape: (1, 1, 1920, 1072, 3)
    print("Batch shape:", batch.shape)

    # # 创建 TrainingVideo 实例
    # import tensorflow as tf
    video_instance = TrainingVideo.make(tf.convert_to_tensor(batch, dtype=tf.uint8))

    print("🎬 TrainingVideo created:")
    print("  batch size:", video_instance.batch_size)
    print("  num frames:", video_instance.num_frames)
    print("  spatial shape:", video_instance.spatial_shape)

    # 可选：获取每帧图像（每帧是 Frame 类型）
    frames = video_instance.get_frames()
    print("  frame count from get_frames():", len(frames))
    print("  shape of frame[0].rgb:", frames[0].rgb.shape)
