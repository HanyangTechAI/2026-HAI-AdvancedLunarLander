"""Smoke tests for the Gymnasium environment wrapper."""

from pathlib import Path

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


def test_environment_runs_without_sun_and_variable_planet_count() -> None:
    """Sunless and single-planet scenarios should still boot and step."""
    sunless_env = AdvancedLunarLanderEnv(scenario_path=Path("configs/sunless_orbits.toml"))
    sunless_observation, _ = sunless_env.reset()
    _, _, terminated, truncated, sunless_info = sunless_env.step(np.zeros(4, dtype=np.float32))
    assert sunless_observation.shape == sunless_env.observation_space.shape
    assert len(sunless_info["bodies"]) == 3
    assert not any(body["kind"] == "sun" for body in sunless_info["bodies"])
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)

    single_env = AdvancedLunarLanderEnv(scenario_path=Path("configs/single_planet_only.toml"))
    single_observation, _ = single_env.reset()
    _, _, _, _, single_info = single_env.step(np.zeros(4, dtype=np.float32))
    assert single_observation.shape == single_env.observation_space.shape
    assert len(single_info["bodies"]) == 1
    assert single_info["bodies"][0]["name"] == "Haven"
