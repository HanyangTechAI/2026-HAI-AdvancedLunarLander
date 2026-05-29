from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from advanced_lunar_lander.rewards import compute_lander_reward


LOCAL_VELOCITY_X_INDEX = 15
LOCAL_VELOCITY_Y_INDEX = 16


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute rewards in recorded replay npz files from jsonl step info.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Recording directory containing npz/ and jsonl/.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory where rewritten npz files will be saved.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "env" / "default_solar_system_random.toml")
    parser.add_argument("--pattern", default="*.npz", help="npz filename glob under input-dir/npz.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the original npz files.")
    args = parser.parse_args()

    input_dir = args.input_dir
    npz_dir = input_dir / "npz"
    jsonl_dir = input_dir / "jsonl"
    output_dir = args.output_dir or input_dir / "reward-recomputed"
    output_npz_dir = npz_dir if args.overwrite else output_dir / "npz"

    source_planet, target_planet, ship_radius = _load_reward_context(args.config)
    paths = sorted(npz_dir.glob(args.pattern))
    if not paths:
        raise SystemExit(f"No npz files matched {npz_dir / args.pattern}.")

    output_npz_dir.mkdir(parents=True, exist_ok=True)
    total_files = 0
    total_steps = 0
    for npz_path in paths:
        jsonl_path = jsonl_dir / f"{npz_path.stem}.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Missing matching jsonl file: {jsonl_path}")

        output_path = output_npz_dir / npz_path.name
        count = recompute_file(npz_path, jsonl_path, output_path, source_planet, target_planet, ship_radius)
        total_files += 1
        total_steps += count
        print(f"{npz_path.name}: rewrote {count} rewards -> {output_path}")

    print(f"done: {total_files} files, {total_steps} transitions")


def recompute_file(
    npz_path: Path,
    jsonl_path: Path,
    output_path: Path,
    source_planet: str,
    target_planet: str,
    ship_radius: float,
) -> int:
    with np.load(npz_path) as data:
        arrays = {key: data[key] for key in data.files}

    step_records = _load_step_records(jsonl_path, source_planet, ship_radius)
    size = int(arrays["size"])
    if len(step_records) != size:
        raise ValueError(f"{npz_path.name}: jsonl steps {len(step_records)} != npz size {size}")

    next_states = arrays["next_states"]
    if next_states.shape[1] <= LOCAL_VELOCITY_X_INDEX:
        raise ValueError(f"{npz_path.name}: next_states does not contain local_velocity_x at index {LOCAL_VELOCITY_X_INDEX}")

    new_rewards = np.empty_like(arrays["rewards"], dtype=np.float32)
    for index, item in enumerate(step_records):
        record = item["record"]
        info = record["info"]
        ship = info["ship"]
        action = record.get("action")
        if action is None:
            action = info.get("requested_action")

        new_rewards[index, 0] = compute_lander_reward(
            previous_target_distance=item["previous_target_distance"],
            target_distance=info["target_distance"],
            previous_source_distance=item["previous_source_distance"],
            source_distance=item["source_distance"],
            target_approach_speed=_target_approach_speed(info, target_planet),
            action=action,
            angular_velocity=ship["angular_velocity"],
            local_velocity_x=next_states[index, LOCAL_VELOCITY_X_INDEX],
            local_velocity_y=next_states[index, LOCAL_VELOCITY_Y_INDEX],
            leg_contacts=ship["leg_contacts"],
            contact=info.get("contact"),
            success=bool(info.get("success", False)),
            terminated=bool(record.get("terminated", False)),
            truncated=bool(record.get("truncated", False)),
            status=str(info.get("status", "")),
            target_planet=target_planet,
        )

    arrays["rewards"] = new_rewards
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **arrays)
    return size


def _load_step_records(jsonl_path: Path, source_planet: str, ship_radius: float) -> list[dict[str, object]]:
    previous_target_by_episode: dict[int, float] = {}
    previous_source_by_episode: dict[int, float] = {}
    step_records: list[dict[str, object]] = []

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            episode = int(record["episode"])
            step = int(record["step"])
            info = record.get("info") or {}

            if step < 0:
                reset_info = info.get("reset") if isinstance(info, dict) else None
                if reset_info is not None and "target_distance" in reset_info:
                    previous_target_by_episode[episode] = float(reset_info["target_distance"])
                if reset_info is not None:
                    previous_source_by_episode[episode] = _source_distance(reset_info, source_planet, ship_radius)
                continue

            if episode not in previous_target_by_episode:
                raise ValueError(f"{jsonl_path.name}:{line_number}: missing reset target_distance for episode {episode}")
            if episode not in previous_source_by_episode:
                raise ValueError(f"{jsonl_path.name}:{line_number}: missing reset source_distance for episode {episode}")

            previous_target_distance = previous_target_by_episode[episode]
            previous_source_distance = previous_source_by_episode[episode]
            if "target_distance" not in info:
                raise ValueError(f"{jsonl_path.name}:{line_number}: missing target_distance")
            source_distance = _source_distance(info, source_planet, ship_radius)

            step_records.append(
                {
                    "record": record,
                    "previous_target_distance": previous_target_distance,
                    "previous_source_distance": previous_source_distance,
                    "source_distance": source_distance,
                }
            )
            previous_target_by_episode[episode] = float(info["target_distance"])
            previous_source_by_episode[episode] = source_distance

    return step_records


def _load_reward_context(config_path: Path) -> tuple[str, str, float]:
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    return str(raw["mission"]["source_planet"]), str(raw["mission"]["target_planet"]), float(raw["ship"]["radius"])


def _source_distance(info: dict[str, object], source_planet: str, ship_radius: float) -> float:
    if "source_distance" in info:
        return float(info["source_distance"])

    ship = info.get("ship")
    bodies = info.get("bodies")
    if not isinstance(ship, dict) or not isinstance(bodies, list):
        raise KeyError("source_distance requires info['ship'] and info['bodies']")

    ship_position = np.asarray(ship["position"], dtype=np.float64)
    for body in bodies:
        if isinstance(body, dict) and body.get("name") == source_planet:
            body_position = np.asarray(body["position"], dtype=np.float64)
            return float(np.linalg.norm(ship_position - body_position) - float(body["radius"]) - ship_radius)
    raise KeyError(f"Unable to find source body {source_planet}")


def _target_approach_speed(info: dict[str, object], target_planet: str) -> float:
    ship = info.get("ship")
    bodies = info.get("bodies")

    if not isinstance(ship, dict) or not isinstance(bodies, list):
        raise KeyError("target_approach_speed requires info['ship'] and info['bodies']")

    ship_pos = np.asarray(ship["position"], dtype=np.float64)
    ship_vel = np.asarray(ship["velocity"], dtype=np.float64)

    for body in bodies:
        if isinstance(body, dict) and body.get("name") == target_planet:
            target_pos = np.asarray(body["position"], dtype=np.float64)
            target_vel = np.asarray(body["velocity"], dtype=np.float64)

            to_target = target_pos - ship_pos
            target_direction = to_target / (np.linalg.norm(to_target) + 1e-6)

            relative_velocity = ship_vel - target_vel
            return float(np.dot(relative_velocity, target_direction))

    raise KeyError(f"Unable to find target body {target_planet}")

if __name__ == "__main__":
    main()
