import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from .agent import Agent
from .datamodule import DataModule
from .buffer import ReplayBuffer

from pathlib import Path
import time


def _trainer(cfg, agent):
    wandb_logger = WandbLogger(
        project=cfg.wandb.project, log_model="all", save_dir=cfg.wandb.output_dir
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
        logger=wandb_logger,
        callbacks=callbacks,
        enable_checkpointing=bool(cfg.checkpoint.enable and cfg.mode.train),
    )

    return trainer


def train(cfg):
    if cfg.runner.seed is not None:
        L.seed_everything(cfg.runner.seed)

    if cfg.paths.agent_checkpoint:
        print(f"Loading agent from checkpoint: {cfg.paths.agent_checkpoint}")
        agent = Agent.load_from_checkpoint(
            cfg.paths.agent_checkpoint, weights_only=False, load_bc_policy=False
        )
    else:
        agent = Agent(cfg.agent)

    buffer = ReplayBuffer(cfg)
    expert_buffer = None
    expert_batch_ratio = _cfg_get(cfg.runner, "expert_batch_ratio", 0.0)
    expert_buffer_load = _cfg_get(cfg.paths, "expert_buffer_load", None)
    if expert_buffer_load and float(expert_batch_ratio or 0.0) > 0.0:
        expert_buffer = ReplayBuffer(cfg, load_path=expert_buffer_load, save_buffer=False)
        expert_batch_size = int(round(cfg.runner.batch_size * float(expert_batch_ratio)))
        normal_batch_size = cfg.runner.batch_size - expert_batch_size
        print(
            "[SAC] Expert replay mixing enabled: "
            f"normal_batch={normal_batch_size}, "
            f"expert_batch={expert_batch_size}, "
            f"path={expert_buffer_load}"
        )

    dm = DataModule(cfg, buffer, expert_buffer=expert_buffer)
    trainer = _trainer(cfg, agent)
    trainer.fit(agent, datamodule=dm)

    return agent, buffer, dm, trainer


def _cfg_get(container, key, default=None):
    if hasattr(container, "get"):
        return container.get(key, default)
    return getattr(container, key, default)
