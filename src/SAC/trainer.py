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
    )

    return trainer


def train(cfg):
    if cfg.runner.seed is not None:
        L.seed_everything(cfg.runner.seed)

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
