from pathlib import Path
import numpy as np
import torch
import time


class ReplayBuffer:
    def __init__(self, cfg, load_path=None, save_buffer=True):
        self.max_size = int(cfg.buffer.max_size)
        self.ptr = 0
        self.size = 0

        self.states = np.empty((self.max_size, cfg.agent.state_dim), dtype=np.float32)
        self.actions = np.empty((self.max_size, cfg.agent.action_dim), dtype=np.float32)
        self.rewards = np.empty((self.max_size, 1), dtype=np.float32)
        self.next_states = np.empty(
            (self.max_size, cfg.agent.state_dim), dtype=np.float32
        )
        self.dones = np.empty((self.max_size, 1), dtype=np.float32)

        self.save_path = None
        buffer_save = _cfg_get(cfg.paths, "buffer_save", None)
        if save_buffer and buffer_save:
            self.save_path = Path(buffer_save)
            self.save_path = self.save_path / f"buffer_{time.strftime('%Y-%m-%d_%H-%M-%S')}"

        buffer_load = load_path if load_path is not None else _cfg_get(cfg.paths, "buffer_load", None)
        if buffer_load:
            self.load(buffer_load)

    def __len__(self):
        return self.size

    def clear(self):
        self.ptr = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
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
        if self.save_path is None:
            return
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
            max_size=self.max_size,
            state_dim=self.states.shape[1],
            action_dim=self.actions.shape[1],
        )

    def load(self, path: str):
        path = Path(path)
        data = np.load(path)
        loaded_size = int(data["size"]) if "size" in data.files else int(data["states"].shape[0])
        if loaded_size > self.max_size:
            raise ValueError(f"Loaded buffer size {loaded_size} exceeds max_size {self.max_size}.")

        self.states[:loaded_size] = data["states"][:loaded_size]
        self.actions[:loaded_size] = data["actions"][:loaded_size]
        self.rewards[:loaded_size] = data["rewards"][:loaded_size]
        self.next_states[:loaded_size] = data["next_states"][:loaded_size]
        self.dones[:loaded_size] = data["dones"][:loaded_size]
        self.ptr = int(data["ptr"]) if "ptr" in data.files else loaded_size % self.max_size
        self.size = loaded_size


def _cfg_get(container, key, default=None):
    if hasattr(container, "get"):
        return container.get(key, default)
    return getattr(container, key, default)
