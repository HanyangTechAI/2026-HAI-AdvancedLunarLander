from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from SAC.networks import PolicyNetwork


STATE_DIM = 76
ACTION_DIM = 4
HIDDEN_DIM = 256
HIDDEN_LAYERS = 1


class HumanReplayDataset(Dataset):
    def __init__(self, npz_path: Path):
        data = np.load(npz_path)
        size = int(data["size"]) if "size" in data.files else len(data["states"])

        self.states = data["states"][:size].astype(np.float32)
        self.actions = data["actions"][:size].astype(np.float32)

        if self.states.shape[1] != STATE_DIM:
            raise ValueError(f"expected state_dim={STATE_DIM}, got {self.states.shape[1]}")
        if self.actions.shape[1] != ACTION_DIM:
            raise ValueError(f"expected action_dim={ACTION_DIM}, got {self.actions.shape[1]}")

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.actions[idx]),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a raw-state BC policy from stable human replay.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("outputs/datasets/human_replay_stable_reward_v2_tailx3.npz"),
        help="Primary stable human replay dataset.",
    )
    parser.add_argument(
        "--fallback-data",
        type=Path,
        default=Path("outputs/datasets/human_replay_stable_reward_v2.npz"),
        help="Dataset used when --data does not exist.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/models/bc_policy_raw.pt"),
        help="Output checkpoint path.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_data_path(data_path: Path, fallback_path: Path) -> Path:
    if data_path.exists():
        return data_path
    if fallback_path.exists():
        print(f"[BC] primary dataset not found: {data_path}")
        print(f"[BC] using fallback dataset: {fallback_path}")
        return fallback_path
    raise FileNotFoundError(f"Neither dataset exists: {data_path} or {fallback_path}")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_path = resolve_data_path(args.data, args.fallback_data)
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = HumanReplayDataset(data_path)
    if len(dataset) < 2:
        raise ValueError("BC dataset must contain at least two transitions.")

    val_size = max(1, int(len(dataset) * args.val_ratio))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = select_device()
    print(f"[BC] device: {device}")
    print(f"[BC] data: {data_path}")
    print(f"[BC] transitions: train={len(train_ds)} val={len(val_ds)}")

    model = PolicyNetwork(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=HIDDEN_DIM,
        hidden_layers=HIDDEN_LAYERS,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0

        for states, actions in train_loader:
            states = states.to(device)
            actions = actions.to(device)

            mu, _ = model(states)
            pred_actions = torch.tanh(mu)
            loss = loss_fn(pred_actions, actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * len(states)

        train_loss = train_loss_sum / len(train_ds)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for states, actions in val_loader:
                states = states.to(device)
                actions = actions.to(device)

                mu, _ = model(states)
                pred_actions = torch.tanh(mu)
                loss = loss_fn(pred_actions, actions)
                val_loss_sum += loss.item() * len(states)

        val_loss = val_loss_sum / len(val_ds)
        print(f"epoch {epoch:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

    torch.save(
        {
            "policy_state_dict": model.state_dict(),
            "state_dim": STATE_DIM,
            "action_dim": ACTION_DIM,
            "normalized": False,
        },
        output_path,
    )
    print(f"[BC] saved: {output_path}")


if __name__ == "__main__":
    main()
