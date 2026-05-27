#!/usr/bin/env bash
set -euo pipefail

# GPU server script: check the server has CUDA devices 0,1,2,3 before running.
# On macOS, CUDA_VISIBLE_DEVICES is usually ignored; use this on the GPU server.

export PYTHONPATH="src:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"

COMMON_ARGS=(
  --config-name advanced_lunar_lander_long
  lightning.max_steps=300000
)

CUDA_VISIBLE_DEVICES=0 uv run python sac-main.py "${COMMON_ARGS[@]}" \
  wandb.project=SAC-exp-A-baseline \
  paths.buffer_load=outputs/datasets/human_replay_stable_reward_v2.npz \
  paths.expert_buffer_load=null \
  agent.bc_policy_path=null \
  runner.expert_batch_ratio=0.0 &

CUDA_VISIBLE_DEVICES=1 uv run python sac-main.py "${COMMON_ARGS[@]}" \
  wandb.project=SAC-exp-B-bc-init \
  paths.buffer_load=outputs/datasets/human_replay_stable_reward_v2.npz \
  paths.expert_buffer_load=null \
  runner.expert_batch_ratio=0.0 &

CUDA_VISIBLE_DEVICES=2 uv run python sac-main.py "${COMMON_ARGS[@]}" \
  wandb.project=SAC-exp-C-bc-expert \
  paths.buffer_load=outputs/datasets/human_replay_stable_reward_v2.npz \
  paths.expert_buffer_load=outputs/datasets/human_replay_stable_reward_v2.npz \
  runner.expert_batch_ratio=0.25 &

CUDA_VISIBLE_DEVICES=3 uv run python sac-main.py "${COMMON_ARGS[@]}" \
  wandb.project=SAC-exp-D-final \
  paths.buffer_load=outputs/datasets/human_replay_stable_reward_v2_tailx3.npz \
  paths.expert_buffer_load=outputs/datasets/human_replay_stable_reward_v2_tailx3.npz \
  runner.expert_batch_ratio=0.25 \
  agent.target_entropy=-2.0 \
  agent.log_alpha_lr=3.0e-5 \
  agent.policy_lr=1.0e-4 &

wait
