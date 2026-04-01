"""Configuration helpers for scenario files.

The config package is deliberately small. It only translates editable TOML
scenario files into strongly-typed Python objects and back again.
"""

from advanced_lunar_lander.config.io import load_scenario, save_scenario

__all__ = ["load_scenario", "save_scenario"]
