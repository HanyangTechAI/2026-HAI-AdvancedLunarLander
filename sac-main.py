import hydra
from omegaconf import DictConfig

from SAC import train, test


CONFIG_PATH = "configs/sac"
CONFIG_NAME = "advanced_lunar_lander.yaml"


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base="1.3")
def main(cfg: DictConfig):
    if cfg.mode.train:
        agent, buffer, dm, trainer = train(cfg)
    elif not cfg.mode.train:
        test(cfg)


if __name__ == "__main__":
    main()
