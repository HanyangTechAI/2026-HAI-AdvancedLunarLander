import numpy as np
import pytorch_lightning as L
import torch

from .networks import PolicyNetwork, TwinQNetwork
from .objectives import loss_log_alpha, loss_policy, loss_q


class Agent(L.LightningModule):
    def __init__(self, cfg=None, load_bc_policy=True, **kwargs):
        super().__init__()
        if cfg is not None:
            self.save_hyperparameters(cfg)
            self.config = cfg
        else:
            self.save_hyperparameters(kwargs)
            self.config = self.hparams

        self.q_network = TwinQNetwork(
            self.config.state_dim,
            self.config.action_dim,
            self.config.q_hidden_dim,
            self.config.q_hidden_layers,
        )
        self.policy_network = PolicyNetwork(
            self.config.state_dim,
            self.config.action_dim,
            self.config.policy_hidden_dim,
            self.config.policy_hidden_layers,
        )
        # This only initializes a fresh run. Full Lightning checkpoint resume restores
        # policy/Q/alpha state afterward, so train(cfg.paths.agent_checkpoint=...) skips it.
        if load_bc_policy:
            self._load_bc_policy_if_configured()

        self.target_q_network = TwinQNetwork(
            self.config.state_dim,
            self.config.action_dim,
            self.config.q_hidden_dim,
            self.config.q_hidden_layers,
        )
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.log_alpha = torch.nn.Parameter(torch.tensor(0.0))

        self.test_mode = False
        self.automatic_optimization = False

    def _load_bc_policy_if_configured(self):
        bc_policy_path = (
            self.config.get("bc_policy_path", None)
            if hasattr(self.config, "get")
            else getattr(self.config, "bc_policy_path", None)
        )

        if bc_policy_path:
            checkpoint = torch.load(
                bc_policy_path, map_location="cpu", weights_only=False
            )
            self.policy_network.load_state_dict(checkpoint["policy_state_dict"])
            print(f"[SAC] Loaded BC policy weights from {bc_policy_path}")

    def set_test(self, test_mode=True):
        self.test_mode = test_mode

    def _sample_action(self, s, deterministic=False):
        mu, log_std = self.policy_network(s)
        std = log_std.exp()
        normal_dist = torch.distributions.Normal(mu, std)

        if deterministic:
            z = mu
        else:
            z = normal_dist.rsample()
        a = torch.tanh(z)

        log_prob = normal_dist.log_prob(z) - torch.log(1 - a.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return a, log_prob

    def training_step(self, buffer_samples, batch_idx):
        q_opt, policy_opt, log_alpha_opt = self.optimizers()

        q_loss = loss_q(self, buffer_samples)
        q_opt.zero_grad()
        self.manual_backward(q_loss)
        q_opt.step()

        policy_loss = loss_policy(self, buffer_samples)
        policy_opt.zero_grad()
        self.manual_backward(policy_loss)
        policy_opt.step()

        log_alpha_loss = loss_log_alpha(self, buffer_samples)
        log_alpha_opt.zero_grad()
        self.manual_backward(log_alpha_loss)
        log_alpha_opt.step()

        self._soft_update_target_q()

        self.log_dict(
            {
                "train/q_loss": q_loss,
                "train/policy_loss": policy_loss,
                "train/alpha_loss": log_alpha_loss,
                "train/alpha": self.log_alpha.exp(),
            },
            prog_bar=True,
        )

    def configure_optimizers(self):
        opt_q = torch.optim.Adam(self.q_network.parameters(), lr=self.config.q_lr)
        opt_p = torch.optim.Adam(
            self.policy_network.parameters(), lr=self.config.policy_lr
        )
        opt_a = torch.optim.Adam([self.log_alpha], lr=self.config.log_alpha_lr)
        return opt_q, opt_p, opt_a

    def _soft_update_target_q(self):
        for param, target_param in zip(
            self.q_network.parameters(), self.target_q_network.parameters()
        ):
            target_param.data.lerp_(param.data, self.config.tau)

    def _np_to_tensor(self, x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float().to(self.device)

        if x.ndim == 1:
            x = x.unsqueeze(0)
        return x

    def forward(self, state):
        state = self._np_to_tensor(state)

        with torch.no_grad():
            action, _ = self._sample_action(state, deterministic=self.test_mode)

        return action.squeeze(0).cpu().numpy()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        step_result = self.trainer.datamodule.step(self)
        if isinstance(step_result, dict):
            reward = step_result["reward"]
            episode_metrics = step_result.get("episode_metrics")
        else:
            reward = step_result
            episode_metrics = None

        self.log("train/step_reward", reward, prog_bar=True)
        if episode_metrics:
            self.log_dict(
                {
                    "train/episode_reward": episode_metrics["episode_reward"],
                    "train/success": float(episode_metrics["success"]),
                    "train/final_target_distance": episode_metrics["final_target_distance"],
                    "train/landed_start_planet": float(episode_metrics["landed_start_planet"]),
                    "train/landed_wrong_body": float(episode_metrics["landed_wrong_body"]),
                },
                prog_bar=False,
            )
