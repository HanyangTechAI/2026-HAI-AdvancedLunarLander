from pathlib import Path
import numpy as np
import torch
import time


class ReplayBuffer:
    def __init__(self, cfg):
        self.max_size = int(cfg.buffer.max_size)
        self.ptr = 0
        self.size = 0
        self.demo_size = 0
        self.online_ptr = 0
        self.demo_ratio = float(cfg.buffer.get("demo_ratio", 0.7))

        self.states = np.empty((self.max_size, cfg.buffer.original_state_dim), dtype=np.float32)
        self.actions = np.empty((self.max_size, cfg.agent.action_dim), dtype=np.float32)
        self.rewards = np.empty((self.max_size, 1), dtype=np.float32)
        self.next_states = np.empty(
            (self.max_size, cfg.buffer.original_state_dim), dtype=np.float32
        )
        self.dones = np.empty((self.max_size, 1), dtype=np.float32)

        if cfg.paths.buffer_save:
            self.save_path = Path(cfg.paths.buffer_save)
            self.save_path = self.save_path / f"buffer_{time.strftime('%Y-%m-%d_%H-%M-%S')}"

        if cfg.paths.buffer_load:
            self.load(cfg.paths.buffer_load)

    def __len__(self):
        return self.size

    def clear(self):
        self.ptr = 0
        self.size = 0
        self.demo_size = 0
        self.online_ptr = 0

    def add(self, state, action, reward, next_state, done):
        online_capacity = self.max_size - self.demo_size
        if online_capacity <= 0:
            raise RuntimeError("Replay buffer has no online capacity. Increase buffer.max_size.")

        write_idx = self.demo_size + self.online_ptr
        self.states[write_idx] = state
        self.actions[write_idx] = action
        self.rewards[write_idx] = reward
        self.next_states[write_idx] = next_state
        self.dones[write_idx] = done

        self.online_ptr = (self.online_ptr + 1) % online_capacity
        self.ptr = self.demo_size + self.online_ptr
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        online_size = max(0, self.size - self.demo_size)
        if self.demo_size > 0 and online_size > 0:
            demo_batch = int(batch_size * self.demo_ratio)
            demo_batch = min(max(demo_batch, 0), batch_size)
            online_batch = batch_size - demo_batch
            demo_idxs = np.random.choice(
                self.demo_size, demo_batch, replace=self.demo_size < demo_batch
            )
            online_idxs = np.random.choice(
                np.arange(self.demo_size, self.size),
                online_batch,
                replace=online_size < online_batch,
            )
            idxs = np.concatenate([demo_idxs, online_idxs])
            np.random.shuffle(idxs)
        else:
            idxs = np.random.choice(
                self.size, batch_size, replace=False if self.size >= batch_size else True
            )

        return (
            torch.from_numpy(self.states[idxs]),
            torch.from_numpy(self.actions[idxs]),
            torch.from_numpy(self.rewards[idxs]),
            torch.from_numpy(self.next_states[idxs]),
            torch.from_numpy(self.dones[idxs]),
        )

    def save(self):
        self.save_path.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.save_path / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}.npz",
            states=self.states[: self.size],
            actions=self.actions[: self.size],
            rewards=self.rewards[: self.size],
            next_states=self.next_states[: self.size],
            dones=self.dones[: self.size],
            ptr=self.ptr,
            size=self.size,
            demo_size=self.demo_size,
            online_ptr=self.online_ptr,
        )

    def load(self, path: str):
        path = Path(path)
        data = np.load(path)

        self.states[: data["states"].shape[0]] = data["states"]
        self.actions[: data["actions"].shape[0]] = data["actions"]
        self.rewards[: data["rewards"].shape[0]] = data["rewards"]
        self.next_states[: data["next_states"].shape[0]] = data["next_states"]
        self.dones[: data["dones"].shape[0]] = data["dones"]
        self.ptr = int(data["ptr"])
        self.size = int(data["size"])
        self.demo_size = int(data["demo_size"]) if "demo_size" in data.files else self.size
        self.online_ptr = int(data["online_ptr"]) if "online_ptr" in data.files else 0
