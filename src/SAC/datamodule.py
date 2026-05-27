import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import pytorch_lightning as L
import torch
from torch.utils.data import DataLoader, IterableDataset
import importlib
import time
from pathlib import Path


class Dataset(IterableDataset):
    def __init__(self, buffer, batch_size, expert_buffer=None, expert_batch_ratio=0.0):
        self.buffer = buffer
        self.batch_size = batch_size
        self.expert_buffer = expert_buffer
        self.expert_batch_ratio = max(0.0, min(1.0, float(expert_batch_ratio or 0.0)))
        self.expert_batch_size = int(round(self.batch_size * self.expert_batch_ratio))
        if self.expert_buffer is None:
            self.expert_batch_size = 0
        self.normal_batch_size = self.batch_size - self.expert_batch_size

    def __iter__(self):
        while True:
            if self.expert_batch_size > 0:
                if (
                    len(self.buffer) >= self.normal_batch_size
                    and len(self.expert_buffer) >= self.expert_batch_size
                ):
                    normal_batch = self.buffer.sample(self.normal_batch_size)
                    expert_batch = self.expert_buffer.sample(self.expert_batch_size)
                    batch = tuple(
                        torch.cat([normal_item, expert_item], dim=0)
                        for normal_item, expert_item in zip(normal_batch, expert_batch)
                    )
                    permutation = torch.randperm(batch[0].shape[0])
                    yield tuple(item[permutation] for item in batch)
                else:
                    time.sleep(0.1)
            elif len(self.buffer) >= self.batch_size:
                yield self.buffer.sample(self.batch_size)
            else:
                time.sleep(0.1)


class DataModule(L.LightningDataModule):
    def __init__(self, cfg, buffer, expert_buffer=None):
        super().__init__()

        if cfg.env.env_module:
            importlib.import_module(cfg.env.env_module)

        env_kwargs = {}
        scenario_path = getattr(cfg.env, "scenario_path", None)
        if scenario_path:
            env_kwargs["scenario_path"] = scenario_path

        render_mode = getattr(cfg.env, "render_mode", None)
        if render_mode is not None:
            env_kwargs["render_mode"] = render_mode

        self.env = gym.make(cfg.env.env_id, **env_kwargs)
        self.buffer = buffer
        self.expert_buffer = expert_buffer
        self.batch_size = cfg.runner.batch_size
        self.warmup_steps = cfg.runner.warmup_steps
        self.expert_batch_ratio = _cfg_get(cfg.runner, "expert_batch_ratio", 0.0)
        self.state, _ = self.env.reset()
        self.step_count = 0
        self.episode_index = 0
        self.episode_reward = 0.0
        self.episode_steps = 0
        self.episode_landed_start_planet = False
        self.episode_landed_wrong_body = False

        if cfg.paths.video_save:
            self.env = RecordVideo(
                self.env,
                Path(cfg.paths.video_save) / f"video_{time.strftime('%Y-%m-%d_%H-%M-%S')}",
                episode_trigger=lambda x: x % cfg.runner.video_save_episode == 0,
            )
            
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
                self.state, _ = self.env.reset()

    def train_dataloader(self):
        return DataLoader(
            Dataset(
                self.buffer,
                self.batch_size,
                expert_buffer=self.expert_buffer,
                expert_batch_ratio=self.expert_batch_ratio,
            ),
            batch_size=None,
        )

    def step(self, agent):
        action = agent(self.state)
        next_state, reward, terminated, truncated, info = self.env.step(action)

        self.buffer.add(self.state, action, reward, next_state, terminated or truncated)
        self.state = next_state
        self._update_episode_tracking(reward, info)
        
        if self.save_buffer and (self.step_count % self.save_buffer_interval == 0):
            self.buffer.save()
        self.step_count += 1

        if terminated or truncated:
            episode_metrics = self._finish_episode(agent, info)
            self.state, _ = self.env.reset()
            return {"reward": reward, "episode_metrics": episode_metrics}
        return {"reward": reward, "episode_metrics": None}

    def _update_episode_tracking(self, reward, info):
        self.episode_reward += float(reward)
        self.episode_steps += 1

        contact = (info or {}).get("contact")
        if not contact:
            return

        body_name = contact.get("body_name")
        landed = bool(contact.get("landed", False))
        hull_contact = bool(contact.get("hull_contact", False))
        if not body_name or not (landed or hull_contact):
            return

        mission = self.env.unwrapped.scenario.mission
        if body_name == mission.source_planet:
            self.episode_landed_start_planet = True
        if body_name != mission.target_planet:
            self.episode_landed_wrong_body = True

    def _finish_episode(self, agent, info):
        info = info or {}
        alpha = float(agent.log_alpha.exp().detach().cpu().item())
        global_step = int(getattr(agent, "global_step", self.step_count))
        metrics = {
            "episode_reward": self.episode_reward,
            "success": bool(info.get("success", False)),
            "status": info.get("status"),
            "reason": info.get("reason"),
            "steps": self.episode_steps,
            "final_target_distance": float(info.get("target_distance", float("nan"))),
            "landed_start_planet": self.episode_landed_start_planet,
            "landed_wrong_body": self.episode_landed_wrong_body,
            "alpha": alpha,
            "global_step": global_step,
        }
        print(
            "[SAC] episode_end "
            f"episode={self.episode_index} "
            f"reward={metrics['episode_reward']:.3f} "
            f"success={metrics['success']} "
            f"status={metrics['status']} "
            f"reason={metrics['reason']} "
            f"steps={metrics['steps']} "
            f"final_target_distance={metrics['final_target_distance']:.3f} "
            f"landed_start_planet={metrics['landed_start_planet']} "
            f"landed_wrong_body={metrics['landed_wrong_body']} "
            f"alpha={metrics['alpha']:.6f} "
            f"global_step={metrics['global_step']}"
        )

        self.episode_index += 1
        self.episode_reward = 0.0
        self.episode_steps = 0
        self.episode_landed_start_planet = False
        self.episode_landed_wrong_body = False
        return metrics


def _cfg_get(container, key, default=None):
    if hasattr(container, "get"):
        return container.get(key, default)
    return getattr(container, key, default)
