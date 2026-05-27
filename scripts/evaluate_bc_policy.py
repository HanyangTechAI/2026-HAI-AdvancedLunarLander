from pathlib import Path
import argparse
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

import advanced_lunar_lander
from SAC.networks import PolicyNetwork


def select_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_bc_policy(policy_path, device):
    checkpoint = torch.load(policy_path, map_location=device, weights_only=False)

    state_dim = int(checkpoint["state_dim"])
    action_dim = int(checkpoint["action_dim"])

    model = PolicyNetwork(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=256,
        hidden_layers=1,
    ).to(device)

    model.load_state_dict(checkpoint["policy_state_dict"])
    model.eval()

    state_mean = torch.as_tensor(
        checkpoint["state_mean"],
        dtype=torch.float32,
        device=device,
    )

    state_std = torch.as_tensor(
        checkpoint["state_std"],
        dtype=torch.float32,
        device=device,
    )

    return model, state_mean, state_std


@torch.no_grad()
def get_action(model, obs, state_mean, state_std, device):
    obs = np.asarray(obs, dtype=np.float32)
    obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)

    obs_norm = (obs_tensor - state_mean) / state_std

    mu, _ = model(obs_norm)
    action = torch.tanh(mu)

    action = action.squeeze(0).cpu().numpy().astype(np.float32)
    action = np.clip(action, -1.0, 1.0)

    return action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=Path("outputs/models/bc_policy.pt"))
    parser.add_argument("--config", type=Path, default=Path("configs/env/default_solar_system_random.toml"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-dir", type=Path, default=Path("outputs/videos/bc_policy"))
    args = parser.parse_args()

    device = select_device()
    print(f"device: {device}")

    model, state_mean, state_std = load_bc_policy(args.policy, device)

    render_mode = "rgb_array" if args.record_video else None

    env = gym.make(
        "AdvancedLunarLander-v0",
        scenario_path=args.config,
        render_mode=render_mode,
    )

    if args.record_video:
        args.video_dir.mkdir(parents=True, exist_ok=True)
        env = RecordVideo(
            env,
            video_folder=str(args.video_dir),
            episode_trigger=lambda episode_id: True,
            name_prefix="bc-policy",
        )

    successes = 0
    total_rewards = []

    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)

        done = False
        episode_reward = 0.0
        step_count = 0
        last_info = info

        while not done:
            action = get_action(model, obs, state_mean, state_std, device)

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            episode_reward += float(reward)
            step_count += 1
            last_info = info

        success = bool(last_info.get("success", False))
        if success:
            successes += 1

        total_rewards.append(episode_reward)

        print(
            f"[episode {episode + 1:03d}] "
            f"success={success} | "
            f"reward={episode_reward:.2f} | "
            f"steps={step_count} | "
            f"status={last_info.get('status')} | "
            f"reason={last_info.get('reason')}"
        )

    success_rate = successes / args.episodes
    avg_reward = sum(total_rewards) / len(total_rewards)

    print()
    print(f"success_rate: {successes}/{args.episodes} = {success_rate:.2%}")
    print(f"avg_reward: {avg_reward:.2f}")

    env.close()


if __name__ == "__main__":
    main()