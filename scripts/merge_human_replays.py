from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DEFAULT_INPUT_DIR = Path("outputs/manual_play/human-data/reward-v2/npz")
DEFAULT_OUTPUT_PATH = Path("outputs/datasets/human_replay_stable_reward_v2_tailx3.npz")


def parse_label(path: Path) -> tuple[str, str | None]:
    stem = path.stem
    parts = stem.split("_")

    efficiency = None
    if parts[-1] in {"1", "0", "-1"}:
        efficiency = parts[-1]
        label_parts = parts[1:-1]
    else:
        label_parts = parts[1:]

    label = "_".join(label_parts).replace("-", "_")
    return label, efficiency


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge stable human replay files with tail oversampling.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--tail-len", type=int, default=200)
    parser.add_argument("--tail-repeat", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir
    output_path = args.output

    if not input_dir.exists():
        raise FileNotFoundError(f"input_dir does not exist: {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    states_list = []
    actions_list = []
    rewards_list = []
    next_states_list = []
    dones_list = []

    used_files = 0
    total_steps = 0
    tail_steps_added = 0

    for path in sorted(input_dir.glob("*.npz")):
        label, _ = parse_label(path)
        if label != "stable":
            continue

        with np.load(path) as data:
            size = int(data["size"]) if "size" in data.files else len(data["states"])

            states = data["states"][:size]
            actions = data["actions"][:size]
            rewards = data["rewards"][:size]
            next_states = data["next_states"][:size]
            dones = data["dones"][:size]

        states_list.append(states)
        actions_list.append(actions)
        rewards_list.append(rewards)
        next_states_list.append(next_states)
        dones_list.append(dones)

        tail_len = min(max(0, args.tail_len), size)
        if tail_len > 0 and args.tail_repeat > 0:
            tail_slice = slice(size - tail_len, size)
            for _ in range(args.tail_repeat):
                states_list.append(states[tail_slice])
                actions_list.append(actions[tail_slice])
                rewards_list.append(rewards[tail_slice])
                next_states_list.append(next_states[tail_slice])
                dones_list.append(dones[tail_slice])
                tail_steps_added += tail_len

        used_files += 1
        total_steps += size

    if not states_list:
        raise RuntimeError(f"No stable replay npz files found in {input_dir}")

    states = np.concatenate(states_list, axis=0).astype(np.float32)
    actions = np.concatenate(actions_list, axis=0).astype(np.float32)
    rewards = np.concatenate(rewards_list, axis=0).astype(np.float32)
    next_states = np.concatenate(next_states_list, axis=0).astype(np.float32)
    dones = np.concatenate(dones_list, axis=0).astype(np.float32)

    np.savez(
        output_path,
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        dones=dones,
        ptr=len(states),
        size=len(states),
        max_size=len(states),
        state_dim=states.shape[1],
        action_dim=actions.shape[1],
    )

    print(f"saved: {output_path}")
    print(f"used_files: {used_files}")
    print(f"stable_steps: {total_steps}")
    print(f"tail_steps_added: {tail_steps_added}")
    print(f"total_steps: {len(states)}")
    print(f"states: {states.shape}")
    print(f"actions: {actions.shape}")
    print(f"rewards: {rewards.shape}")
    print(f"dones: {dones.shape}")


if __name__ == "__main__":
    main()
