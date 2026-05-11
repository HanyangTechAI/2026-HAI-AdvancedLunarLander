import pytorch_lightning as L
from .agent import Agent
from .datamodule import DataModule
from .buffer import ReplayBuffer

from pathlib import Path
import time

import torch

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import importlib


def test(cfg):
    if cfg.runner.seed is not None:
        L.seed_everything(cfg.runner.seed)

    agent = Agent.load_from_checkpoint(cfg.paths.agent_checkpoint, weights_only=False)
    agent.set_test(test_mode=True)
    agent.eval()

    if cfg.env.env_module:
        importlib.import_module(cfg.env.env_module)
    env = gym.make(cfg.env.env_id, render_mode=cfg.env.render_mode)

    if cfg.paths.video_save:
        env = RecordVideo(
            env,
            Path(cfg.paths.video_save) / f"test_{time.strftime('%Y-%m-%d_%H-%M-%S')}",
            episode_trigger=lambda x: x % cfg.runner.video_save_interval == 0,
        )

    for episode in range(cfg.test.episodes):
        total_reward = 0
        state, _ = env.reset()
        done = False
        while not done:
            action = agent(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            state = next_state
            done = terminated or truncated
            total_reward += reward

        print(f"Episode {episode + 1}: Total Reward = {total_reward}")

    env.close()