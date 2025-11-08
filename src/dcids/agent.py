# dcids/agent.py
import logging
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from dcids.models import DCIDSModelFactory
from dcids.utils import (
    reparameterization_trick,
    calculate_kl_divergence,
    calculate_kl_divergence_raw,
)

logger = logging.getLogger(__name__)


def _ensure_action_index(a: torch.Tensor, num_actions: int) -> torch.Tensor:
    """
    Ensure action tensor is shape [B,1], dtype long, and in [0, num_actions-1].
    This avoids one-hot errors when actions come in as float/shape [B].
    """
    if a.dim() == 1:
        a = a.unsqueeze(1)
    a = a.long()
    # Clamping is a safety net; ideally data are valid already.
    return a.clamp_(0, num_actions - 1)


class DCIDSAgent:
    """
    Paper-faithful agent:

    - Prior update:  L1(s,a_T) = KL(q_phi(z|s,a_T) || p_theta(z|s)), ONLY updates prior_net.
    - RL update:     TD on Q using z ~ q_phi(z|s,a_t) (recognition learns via reward),
                     bootstrap targets built from z_next = mu_p(s_{t+1}) (prior) to avoid label leakage.
    """

    def __init__(self, model_factory: DCIDSModelFactory, train_cfg, device: torch.device):
        self.train_cfg = train_cfg
        self.device = device
        self.action_dim = model_factory.num_actions
        self.gamma = train_cfg.gamma
        self.use_double_dqn = train_cfg.use_double_dqn
        self.use_prior_kl_raw = bool(getattr(train_cfg, 'prior_kl_raw', False))
        self._prior_kl_fn = (
            calculate_kl_divergence_raw if self.use_prior_kl_raw else calculate_kl_divergence
        )
        self.prior_grad_clip_norm = getattr(train_cfg, 'prior_grad_clip_norm', None)

        # Nets (encoder + decoder stack)
        self.value_network = model_factory.create_value_network().to(device)
        self.encoder = self.value_network.encoder
        self.decoder = self.value_network.decoder
        self.prior_net = self.encoder.prior
        self.recognition_net = self.encoder.recognition
        self.value_net_main = self.decoder.main_q
        self.value_net_target = self.decoder.target_q
        self.value_net_target.load_state_dict(self.value_net_main.state_dict())
        self.value_net_target.eval()

        # Opts (revert to Adam for RL as before)
        self.optimizer_prior = optim.Adam(self.prior_net.parameters(), lr=train_cfg.lr_prior)
        rl_params = list(self.recognition_net.parameters()) + list(self.value_net_main.parameters())
        self.optimizer_q_rl = optim.Adam(rl_params, lr=train_cfg.lr_q_rl)

        # Paper Eq. (11): squared TD error
        self.mse_loss = nn.MSELoss()

    @torch.no_grad()
    def _bootstrap_target(self, next_states_s: torch.Tensor) -> torch.Tensor:
        """
        Build y_t targets using the PRIOR for z_{t+1}.
        Double-DQN option matches the paper's stabilization intent.
        Returns tensor of shape [B,1].
        """
        # Use prior mean as z_next (deterministic bootstrap)
        next_mu_p, _ = self.prior_net(next_states_s)
        z_next = next_mu_p

        if self.use_double_dqn:
            q_main_next = self.value_net_main(z_next, next_states_s)                  # [B, A]
            a_star = q_main_next.argmax(dim=1, keepdim=True)                          # [B, 1]
            q_target_next = self.value_net_target(z_next, next_states_s).gather(1, a_star)  # [B,1]
        else:
            q_target_next = self.value_net_target(z_next, next_states_s).max(dim=1, keepdim=True)[0]  # [B,1]
        return q_target_next

    def train_step(self, batch: Tuple[torch.Tensor, ...]) -> Tuple[float, float, float]:
        """
        batch = (states_s, actions_a_t, rewards_r, next_states_s, dones, true_actions_a_t)
        All tensors are expected on the correct device beforehand.
        Returns: (td_loss, kl_loss, avg_q)
        """
        states_s, actions_a_t, rewards_r, next_states_s, dones, true_actions_a_t = batch

        # --- Sanitize actions (prevents one-hot runtime errors upstream) ---
        actions_a_t = _ensure_action_index(actions_a_t, self.action_dim)       # [B,1], long
        true_actions_a_t = _ensure_action_index(true_actions_a_t, self.action_dim)

        # ========== 1) PRIOR update with KL(q||p) using TRUE labels (recognition frozen) ==========
        self.prior_net.train()
        self.recognition_net.eval()
        with torch.no_grad():
            mu_q_T, log_var_q_T = self.recognition_net(states_s, true_actions_a_t)  # q_phi(z|s, a_T)
        mu_p, log_var_p = self.prior_net(states_s)                                   # p_theta(z|s)

        # KL(q||p) per Eq. (5)
        kl_loss = self._prior_kl_fn(mu_q_T, log_var_q_T, mu_p, log_var_p)
        self.optimizer_prior.zero_grad()
        kl_loss.backward()
        if self.prior_grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.prior_net.parameters(), float(self.prior_grad_clip_norm))
        self.optimizer_prior.step()
        self.prior_net.eval()

        # ========== 2) RL update: recognition + main Q via TD, targets from PRIOR ==========
        self.recognition_net.train()
        self.value_net_main.train()
        self.value_net_target.eval()

        # Targets y_t
        with torch.no_grad():
            q_target_next = self._bootstrap_target(next_states_s)                    # [B,1]
            y_t = rewards_r + (1.0 - dones) * (self.gamma * q_target_next)           # [B,1]

        # Current Q(s_t, a_t) using z from recognition
        # To reduce TD variance (paper allows), optionally use deterministic z = mu instead of sampling
        mu_q_rl, log_var_q_rl = self.recognition_net(states_s, actions_a_t)
        z_now = reparameterization_trick(mu_q_rl, log_var_q_rl)
        q_values_all = self.value_net_main(z_now, states_s)                          # [B, A]
        q_pred = q_values_all.gather(1, actions_a_t)                                  # [B,1]

        td_loss = self.mse_loss(q_pred, y_t)

        self.optimizer_q_rl.zero_grad()
        td_loss.backward()
        # Gradient clipping for stability (as before)
        torch.nn.utils.clip_grad_norm_(
            list(self.recognition_net.parameters()) + list(self.value_net_main.parameters()),
            max_norm=1.0
        )
        self.optimizer_q_rl.step()

        avg_q = q_pred.mean().item()
        return td_loss.item(), kl_loss.item(), avg_q
