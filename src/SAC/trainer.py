import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

from .agent import Agent
from .datamodule import DataModule
from .buffer import ReplayBuffer

from pathlib import Path
import time
import json


def _trainer(cfg, agent):
    logger = (
        WandbLogger(
            project=cfg.wandb.project, log_model="all", save_dir=cfg.wandb.output_dir
        )
        if cfg.wandb.get("enable", True)
        else CSVLogger(save_dir=cfg.wandb.output_dir, name=cfg.wandb.project)
    )

    callbacks = []
    if cfg.checkpoint.enable and cfg.mode.train:
        checkpoint_callback = ModelCheckpoint(
            dirpath=(
                Path(cfg.paths.output_dir)
                / f"checkpoints_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
            ),
            filename="epoch-{epoch:02d}-step-{step:05d}",
            save_top_k=-1,
            every_n_train_steps=cfg.checkpoint.every_n_train_steps,
            save_last=True,
        )
        callbacks.append(checkpoint_callback)

    trainer = L.Trainer(
        **cfg.lightning,
        logger=logger,
        callbacks=callbacks,
    )

    return trainer


def train(cfg):
    if cfg.runner.seed is not None:
        L.seed_everything(cfg.runner.seed)

    _refresh_buffer_rewards_if_needed(cfg)

    if cfg.paths.agent_checkpoint:
        print(f"Loading agent from checkpoint: {cfg.paths.agent_checkpoint}")
        agent = Agent.load_from_checkpoint(
            cfg.paths.agent_checkpoint, weights_only=False
        )
    else:
        agent = Agent(cfg.agent)

    buffer = ReplayBuffer(cfg)
    dm = DataModule(cfg, buffer)
    trainer = _trainer(cfg, agent)
    trainer.fit(agent, datamodule=dm)

    return agent, buffer, dm, trainer


def _refresh_buffer_rewards_if_needed(cfg):
    if not cfg.paths.buffer_load:
        return

    buffer_path = Path(cfg.paths.buffer_load)
    summary_path = buffer_path.with_suffix(buffer_path.suffix + ".summary.json")
    if not summary_path.exists():
        print(f"Skipping reward freshness check: missing summary file {summary_path}")
        return

    from scripts.merge_npz.app import (
        DEFAULT_REWARD_CONFIG,
        ZipSession,
        index_zip,
        merge_records,
    )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sources = summary.get("sources") or []
    if not sources:
        raise RuntimeError(f"Cannot refresh rewards for {buffer_path}: summary has no source list.")

    source_zip_text = summary.get("source_zip_path") or summary.get("source_zip_filename")
    if not source_zip_text:
        source_zip_text = "Human_Play_Data.zip"

    source_zip = Path(source_zip_text)
    if not source_zip.exists() and summary.get("source_zip_filename"):
        source_zip = Path(summary["source_zip_filename"])
    if not source_zip.exists():
        raise RuntimeError(
            f"Cannot refresh rewards for {buffer_path}: source zip is unavailable. "
            "Rebuild the replay buffer with scripts/merge_npz/app.py."
        )

    print(f"Refreshing replay rewards before training: {buffer_path}")
    records, summaries = index_zip(source_zip)
    session = ZipSession(source_zip, source_zip.name, records, summaries)
    merge_records(
        session,
        sources,
        buffer_path,
        int(summary.get("target_buffer_max_size") or cfg.buffer.max_size),
        True,
        Path(summary.get("reward_config_path") or DEFAULT_REWARD_CONFIG),
    )
