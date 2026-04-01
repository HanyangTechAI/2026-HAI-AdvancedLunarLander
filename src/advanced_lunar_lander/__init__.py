"""Top-level package for the Advanced Lunar Lander subsystem.

This package exposes a reusable 2D interplanetary lander simulation that can be
used in three different ways:

1. As a standalone physics simulation.
2. As a Gymnasium custom environment.
3. As a pygame-based interactive sandbox.

The package registers a Gymnasium environment on import so that
`gym.make("AdvancedLunarLander-v0")` works once the package is installed.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"

try:
    from gymnasium.envs.registration import register

    register(
        id="AdvancedLunarLander-v0",
        entry_point="advanced_lunar_lander.envs:AdvancedLunarLanderEnv",
    )
except Exception:
    pass
