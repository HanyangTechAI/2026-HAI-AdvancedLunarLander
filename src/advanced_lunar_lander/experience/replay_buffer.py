from pathlib import Path
import numpy as np
import torch
import time


class ReplayBuffer:
    def __init__(
        self,
        max_size,
        state_dim=None,
        action_dim=None,
        save_dir=None,
        load_path=None,
    ):
        if state_dim is None and action_dim is None and hasattr(max_size, "buffer"):
            cfg = max_size
            max_size = cfg.buffer.max_size
            state_dim = cfg.agent.state_dim
            action_dim = cfg.agent.action_dim
            save_dir = cfg.paths.buffer_save
            load_path = cfg.paths.buffer_load

        if state_dim is None or action_dim is None:
            raise ValueError("state_dim and action_dim are required unless a SAC config is provided.")

        self.max_size = int(max_size)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.ptr = 0
        self.size = 0

        self.states = np.empty((self.max_size, self.state_dim), dtype=np.float32)
        self.actions = np.empty((self.max_size, self.action_dim), dtype=np.float32)
        self.rewards = np.empty((self.max_size, 1), dtype=np.float32)
        self.next_states = np.empty((self.max_size, self.state_dim), dtype=np.float32)
        self.dones = np.empty((self.max_size, 1), dtype=np.float32)

        self.save_path = None
        if save_dir:
            self.save_path = Path(save_dir) / f"buffer_{time.strftime('%Y-%m-%d_%H-%M-%S')}"

        if load_path:
            self.load(load_path)

    @classmethod
    def from_cfg(cls, cfg):
        return cls(cfg)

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
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer.")

        idxs = np.random.choice(
            self.size,
            batch_size,
            replace=False if self.size >= batch_size else True,
        )

        return (
            torch.from_numpy(self.states[idxs]),
            torch.from_numpy(self.actions[idxs]),
            torch.from_numpy(self.rewards[idxs]),
            torch.from_numpy(self.next_states[idxs]),
            torch.from_numpy(self.dones[idxs]),
        )

    def save(self, path=None):
        if path is None:
            if self.save_path is None:
                raise ValueError("No save path configured. Pass `path` or initialize with `save_dir`.")
            self.save_path.mkdir(parents=True, exist_ok=True)
            path = self.save_path / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}.npz"
        else:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            path,
            states=self.states[: self.size],
            actions=self.actions[: self.size],
            rewards=self.rewards[: self.size],
            next_states=self.next_states[: self.size],
            dones=self.dones[: self.size],
            ptr=self.ptr,
            size=self.size,
            max_size=self.max_size,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
        )
        return Path(path)

    def load(self, path):
        data = np.load(Path(path))
        loaded_size = int(data["size"])
        if loaded_size > self.max_size:
            raise ValueError(f"Loaded buffer size {loaded_size} exceeds max_size {self.max_size}.")

        state_dim = int(data["states"].shape[1])
        action_dim = int(data["actions"].shape[1])
        if state_dim != self.state_dim or action_dim != self.action_dim:
            raise ValueError(
                "Loaded buffer dimensions do not match this buffer: "
                f"state_dim {state_dim} != {self.state_dim} or action_dim {action_dim} != {self.action_dim}."
            )

        self.states[:loaded_size] = data["states"]
        self.actions[:loaded_size] = data["actions"]
        self.rewards[:loaded_size] = data["rewards"]
        self.next_states[:loaded_size] = data["next_states"]
        self.dones[:loaded_size] = data["dones"]
        self.ptr = int(data["ptr"])
        self.size = loaded_size
