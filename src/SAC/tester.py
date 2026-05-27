import pytorch_lightning as L
from .agent import Agent

from pathlib import Path
import time
import csv

import torch

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import importlib


def test(cfg):
    if cfg.runner.seed is not None:
        L.seed_everything(cfg.runner.seed)

    checkpoint_path = cfg.paths.agent_checkpoint
    checkpoint_global_step = _checkpoint_global_step(checkpoint_path)
    agent = Agent.load_from_checkpoint(
        checkpoint_path, weights_only=False, load_bc_policy=False
    )
    agent.set_test(test_mode=True)
    agent.eval()

    if cfg.env.env_module:
        importlib.import_module(cfg.env.env_module)

    env_kwargs = {}
    scenario_path = getattr(cfg.env, "scenario_path", None)
    if scenario_path:
        env_kwargs["scenario_path"] = scenario_path

    render_mode = getattr(cfg.env, "render_mode", None)
    if render_mode is None and hasattr(cfg, "test"):
        render_mode = _cfg_get(cfg.test, "render_mode", None)
    if render_mode is not None:
        env_kwargs["render_mode"] = render_mode

    env = gym.make(cfg.env.env_id, **env_kwargs)

    if cfg.paths.video_save:
        env = RecordVideo(
            env,
            Path(cfg.paths.video_save) / f"test_{time.strftime('%Y-%m-%d_%H-%M-%S')}",
            episode_trigger=lambda x: x % cfg.runner.video_save_interval == 0,
        )

    rows = []
    alpha = float(agent.log_alpha.exp().detach().cpu().item())
    mission = env.unwrapped.scenario.mission

    for episode in range(cfg.test.episodes):
        total_reward = 0.0
        state, _ = env.reset()
        done = False
        steps = 0
        last_info = {}
        landed_start_planet = False
        landed_wrong_body = False
        while not done:
            action = agent(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            state = next_state
            done = terminated or truncated
            total_reward += float(reward)
            steps += 1
            last_info = info

            contact = (info or {}).get("contact")
            if contact:
                body_name = contact.get("body_name")
                touched = bool(contact.get("landed", False) or contact.get("hull_contact", False))
                if touched and body_name == mission.source_planet:
                    landed_start_planet = True
                if touched and body_name != mission.target_planet:
                    landed_wrong_body = True

            if render_mode == "human":
                env.render()

        success = bool(last_info.get("success", False))
        status = last_info.get("status")
        reason = last_info.get("reason")
        final_target_distance = float(last_info.get("target_distance", float("nan")))

        row = {
            "checkpoint_path": str(checkpoint_path),
            "episode": episode + 1,
            "reward": total_reward,
            "success": success,
            "status": status,
            "reason": reason,
            "steps": steps,
            "final_target_distance": final_target_distance,
            "alpha": alpha,
            "global_step": checkpoint_global_step,
            "landed_start_planet": landed_start_planet,
            "landed_wrong_body": landed_wrong_body,
        }
        rows.append(row)

        print(
            f"Episode {episode + 1}: "
            f"reward={total_reward:.3f}, "
            f"success={success}, "
            f"status={status}, "
            f"reason={reason}, "
            f"steps={steps}, "
            f"final_target_distance={final_target_distance:.3f}, "
            f"landed_start_planet={landed_start_planet}, "
            f"landed_wrong_body={landed_wrong_body}, "
            f"alpha={alpha:.6f}, "
            f"global_step={checkpoint_global_step}"
        )

    _append_eval_summary(cfg, rows)
    env.close()


def _append_eval_summary(cfg, rows):
    if not rows:
        return

    output_dir = Path(_cfg_get(cfg.paths, "output_dir", "outputs"))
    csv_path = output_dir / "eval_logs" / "eval_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "checkpoint_path",
        "episode",
        "reward",
        "success",
        "status",
        "reason",
        "steps",
        "final_target_distance",
        "alpha",
        "global_step",
        "landed_start_planet",
        "landed_wrong_body",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"[SAC] eval summary appended: {csv_path}")


def _checkpoint_global_step(checkpoint_path):
    if not checkpoint_path:
        return 0
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        return 0
    return int(checkpoint.get("global_step", 0))


def _cfg_get(container, key, default=None):
    if hasattr(container, "get"):
        return container.get(key, default)
    return getattr(container, key, default)
