"""Command-line entry points for the Advanced Lunar Lander subsystem.

This module exposes two interactive pygame modes:

- `play`: pure playable mode with no tuning panel.
- `tune`: the same sandbox plus the right-side live parameter editor.

It also keeps the headless `simulate` and `env-demo` helpers for deterministic
rollouts and Gymnasium smoke tests.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from advanced_lunar_lander.config import load_scenario
from advanced_lunar_lander.envs import AdvancedLunarLanderEnv
from advanced_lunar_lander.sim.physics import SolarSystemSimulation


def main() -> None:
    """Dispatch the command-line interface for the simulator package."""
    parser = argparse.ArgumentParser(description="Advanced Lunar Lander sandbox")
    subparsers = parser.add_subparsers(dest="command", required=True)

    play_parser = subparsers.add_parser("play", help="Launch the pure playable pygame mode")
    play_parser.add_argument("--config", type=Path, default=_default_config_path())
    play_parser.add_argument("--width", type=int, default=1440)
    play_parser.add_argument("--height", type=int, default=900)
    play_parser.add_argument("--control-scheme", choices=("qe", "jl"), default="qe")
    _add_recording_args(play_parser)

    tune_parser = subparsers.add_parser("tune", help="Launch the pygame sandbox with the tuning panel")
    tune_parser.add_argument("--config", type=Path, default=_default_config_path())
    tune_parser.add_argument("--width", type=int, default=1440)
    tune_parser.add_argument("--height", type=int, default=900)
    tune_parser.add_argument("--control-scheme", choices=("qe", "jl"), default="qe")
    _add_recording_args(tune_parser)

    sim_parser = subparsers.add_parser("simulate", help="Run a headless deterministic rollout")
    sim_parser.add_argument("--config", type=Path, default=_default_config_path())
    sim_parser.add_argument("--steps", type=int, default=600)
    sim_parser.add_argument("--action", type=str, default="0,0,0,0")
    sim_parser.add_argument("--trace-out", type=Path, default=None)

    env_parser = subparsers.add_parser("env-demo", help="Smoke-test the Gymnasium environment")
    env_parser.add_argument("--config", type=Path, default=_default_config_path())
    env_parser.add_argument("--steps", type=int, default=120)

    replay_parser = subparsers.add_parser("replay", help="Replay a saved experience buffer")
    replay_parser.add_argument("--replay", type=Path, required=True)
    replay_parser.add_argument("--width", type=int, default=960)
    replay_parser.add_argument("--height", type=int, default=720)
    replay_parser.add_argument("--fps", type=int, default=30)

    args = parser.parse_args()

    if args.command == "play":
        from advanced_lunar_lander.game.playable import run_game

        run_game(
            config_path=args.config,
            width=args.width,
            height=args.height,
            control_scheme=args.control_scheme,
            tuning_enabled=False,
            record_path=args.record_experience,
            record_buffer_size=args.record_buffer_size,
            record_info=not args.no_record_info,
            record_frames=args.record_frames,
            record_frame_stride=args.record_frame_stride,
        )
        return

    if args.command == "tune":
        from advanced_lunar_lander.game.playable import run_game

        run_game(
            config_path=args.config,
            width=args.width,
            height=args.height,
            control_scheme=args.control_scheme,
            tuning_enabled=True,
            record_path=args.record_experience,
            record_buffer_size=args.record_buffer_size,
            record_info=not args.no_record_info,
            record_frames=args.record_frames,
            record_frame_stride=args.record_frame_stride,
        )
        return

    if args.command == "simulate":
        run_simulation(args.config, args.steps, args.action, args.trace_out)
        return

    if args.command == "env-demo":
        run_env_demo(args.config, args.steps)
        return

    if args.command == "replay":
        from advanced_lunar_lander.experience import run_replay_viewer

        run_replay_viewer(args.replay, width=args.width, height=args.height, fps=args.fps)


def run_simulation(config_path: Path, steps: int, action_text: str, trace_out: Path | None) -> None:
    """Run a deterministic rollout and optionally export a CSV trace."""
    scenario = load_scenario(config_path)
    simulation = SolarSystemSimulation(scenario)
    result = simulation.reset()
    action = _parse_action(action_text)
    trace_rows: list[dict[str, float | str]] = []

    for _ in range(steps):
        result = simulation.step(action)
        trace_rows.append(
            {
                "time": result.elapsed_time,
                "x": float(result.ship.position[0]),
                "y": float(result.ship.position[1]),
                "vx": float(result.ship.velocity[0]),
                "vy": float(result.ship.velocity[1]),
                "angle": result.ship.angle,
                "angular_velocity": result.ship.angular_velocity,
                "rotation_direction": result.ship.rotation_direction,
                "left_leg": float(result.ship.leg_contacts[0]),
                "right_leg": float(result.ship.leg_contacts[1]),
                "fuel": result.ship.fuel,
                "status": result.status,
            }
        )
        if result.terminated or result.truncated:
            break

    if trace_out is not None:
        with trace_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trace_rows[0].keys()) if trace_rows else [])
            if trace_rows:
                writer.writeheader()
                writer.writerows(trace_rows)

    print(f"scenario: {scenario.name}")
    print(f"status: {result.status}")
    print(f"reason: {result.reason}")
    print(f"time: {result.elapsed_time:.2f}s after {result.step_count} steps")
    print(f"position: ({result.ship.position[0]:.2f}, {result.ship.position[1]:.2f})")
    print(f"velocity: ({result.ship.velocity[0]:.2f}, {result.ship.velocity[1]:.2f})")
    print(f"fuel: {result.ship.fuel:.2f}")
    print(f"rotation_direction: {result.ship.rotation_direction:.0f}")
    print(f"leg_contacts: {int(result.ship.leg_contacts[0])}, {int(result.ship.leg_contacts[1])}")
    if trace_out is not None and trace_rows:
        print(f"trace_out: {trace_out}")


def run_env_demo(config_path: Path, steps: int) -> None:
    """Run a short random-policy rollout to verify the Gym environment boots."""
    env = AdvancedLunarLanderEnv(scenario_path=config_path)
    observation, info = env.reset()
    total_reward = 0.0
    for _ in range(steps):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    print(f"observation_shape: {observation.shape}")
    print(f"total_reward: {total_reward:.3f}")
    print(f"status: {info['status']}")
    print(f"rotation_direction: {info['ship']['rotation_direction']}")
    print(f"leg_contacts: {info['ship']['leg_contacts']}")
    print(f"fuel: {info['ship']['fuel']:.2f}")


def _parse_action(text: str) -> np.ndarray:
    """Parse a 4-value comma-separated action string into a NumPy vector."""
    values = [float(value.strip()) for value in text.split(",")]
    if len(values) != 4:
        raise ValueError("--action must provide four comma-separated values")
    return np.asarray(values, dtype=np.float64)


def _add_recording_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--record-experience", type=Path, default=None)
    parser.add_argument("--record-buffer-size", type=int, default=100000)
    parser.add_argument("--no-record-info", action="store_true")
    parser.add_argument("--record-frames", action="store_true")
    parser.add_argument("--record-frame-stride", type=int, default=1)


def _default_config_path() -> Path:
    """Return the repository default scenario path."""
    return Path(__file__).resolve().parents[2] / "configs" / "env" / "default_solar_system.toml"
