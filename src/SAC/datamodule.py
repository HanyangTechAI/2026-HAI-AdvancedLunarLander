import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import pytorch_lightning as L
from torch.utils.data import DataLoader, IterableDataset
import importlib
import time
from pathlib import Path
import wandb

class Dataset(IterableDataset):
    def __init__(self, buffer, batch_size):
        self.buffer = buffer
        self.batch_size = batch_size

    def __iter__(self):
        while True:
            if len(self.buffer) >= self.batch_size:
                yield self.buffer.sample(self.batch_size)
            else:
                time.sleep(0.1)


class DataModule(L.LightningDataModule):
    def __init__(self, cfg, buffer):
        super().__init__()

        if cfg.env.env_module:
            importlib.import_module(cfg.env.env_module)

        env_kwargs = {}
        if cfg.env.get("scenario_path"):
            env_kwargs["scenario_path"] = cfg.env.scenario_path
        if cfg.env.render_mode is not None:
            env_kwargs["render_mode"] = cfg.env.render_mode
        self.env = gym.make(cfg.env.env_id, **env_kwargs)
        self.buffer = buffer
        self.batch_size = cfg.runner.batch_size
        self.warmup_steps = cfg.runner.warmup_steps
        self.step_count = 0
        self.episode_count = 0
        self.logged_videos = set()
        self.video_dir = None
        self.video_table = None

        if cfg.paths.video_save:
            self.video_dir = (
                Path(cfg.paths.video_save)
                / f"video_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
            )
            self.video_dir.mkdir(parents=True, exist_ok=True)

            self.env = RecordVideo(
                self.env,
                video_folder=str(self.video_dir),
                episode_trigger=lambda x: x % cfg.runner.video_save_episode == 0,
            )

        self.state, _ = self.env.reset()
            
        self.save_buffer = cfg.paths.buffer_save
        self.save_buffer_interval = cfg.runner.buffer_save_interval

    def setup(self, stage=None):
        for _ in range(self.warmup_steps):
            action = self.env.action_space.sample()
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            self.buffer.add(
                self.state, action, reward, next_state, terminated or truncated
            )
            self.state = next_state
            if terminated or truncated:
                self.finish_episode()

    def train_dataloader(self):
        return DataLoader(Dataset(self.buffer, self.batch_size), batch_size=None)

    def step(self, agent):
        action = agent(self.state)
        next_state, reward, terminated, truncated, _ = self.env.step(action)

        self.buffer.add(self.state, action, reward, next_state, terminated or truncated)
        self.state = next_state
        
        if self.save_buffer and (self.step_count % self.save_buffer_interval == 0):
            self.buffer.save()
        self.step_count += 1

        if terminated or truncated:
            self.finish_episode()
        return reward
    def finish_episode(self):
        self.log_latest_video_to_wandb()

        self.episode_count += 1
        self.state, _ = self.env.reset()

    def log_latest_video_to_wandb(self):
        if self.video_dir is None:
            return

        if wandb.run is None:
            return

        if self.video_table is None:
            self.video_table = wandb.Table(
                columns=["episode", "step", "video_path", "video"]
            )

        video_files = sorted(self.video_dir.glob("*.mp4"))

        for video_path in video_files:
            if video_path in self.logged_videos:
                continue

            if video_path.exists() and video_path.stat().st_size > 0:
                print(f"[wandb video upload] {video_path}")

                self.video_table.add_data(
                    self.episode_count,
                    self.step_count,
                    str(video_path),
                    wandb.Video(str(video_path), format="mp4"),
                )

                wandb.log({
                    "train/video_table": self.video_table
                })

                self.logged_videos.add(video_path)