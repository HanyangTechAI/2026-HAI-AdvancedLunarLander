"""Smoke tests for the Gymnasium environment wrapper."""

import numpy as np

from advanced_lunar_lander.envs import AdvancedLunarLanderEnv


def test_environment_observation_shape_and_state_fields() -> None:
    """Reset should expose the requested observation and diagnostic fields."""
    env = AdvancedLunarLanderEnv()
    observation, info = env.reset()

    assert observation.shape == env.observation_space.shape
    assert "rotation_direction" in info["ship"]
    assert "leg_contacts" in info["ship"]
    assert "fuel" in info["ship"]
    assert info["ship"]["leg_contacts"].shape == (2,)


def test_environment_step_runs() -> None:
    """A single zero-action step should run without crashing."""
    env = AdvancedLunarLanderEnv()
    env.reset()
    observation, reward, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))

    assert observation.shape == env.observation_space.shape
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["ship"]["fuel"] >= 0.0
