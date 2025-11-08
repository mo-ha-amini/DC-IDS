import torch
import torch.nn as nn
from typing import Tuple
import logging
from dcids.utils import to_one_hot

logger = logging.getLogger(__name__)


class PriorNetwork(nn.Module):
    def __init__(self, s_dim: int, z_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(s_dim, 86)
        self.fc2 = nn.Linear(86, 50)
        self.fc3 = nn.Linear(50, 20)
        self.fc4 = nn.Linear(20, 20)
        self.mu_head = nn.Linear(20, z_dim)
        self.logvar_head = nn.Linear(20, z_dim)
        self.act = nn.Softplus()

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.act(self.fc1(s))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        x = self.act(self.fc4(x))
        mu = self.mu_head(x)
        logvar = self.logvar_head(x)
        return mu, logvar


class RecognitionNetwork(nn.Module):
    def __init__(self, s_dim: int, num_actions: int, z_dim: int):
        super().__init__()
        self.num_actions = num_actions
        in_dim = s_dim + num_actions
        self.fc1 = nn.Linear(in_dim, 86)
        self.fc2 = nn.Linear(86, 50)
        self.fc3 = nn.Linear(50, 20)
        self.fc4 = nn.Linear(20, 20)
        self.mu_head = nn.Linear(20, z_dim)
        self.logvar_head = nn.Linear(20, z_dim)
        self.act = nn.Softplus()

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if a.dim() == 1 or (a.dim() == 2 and a.shape[1] == 1):
            a_onehot = to_one_hot(a, self.num_actions)
        else:
            a_onehot = a
        x = torch.cat([s, a_onehot], dim=-1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        x = self.act(self.fc4(x))
        mu = self.mu_head(x)
        logvar = self.logvar_head(x)
        return mu, logvar


class Encoder(nn.Module):
    """Wraps prior and recognition networks for easier access and saving."""

    def __init__(self, s_dim: int, num_actions: int, z_dim: int):
        super().__init__()
        self.prior = PriorNetwork(s_dim, z_dim)
        self.recognition = RecognitionNetwork(s_dim, num_actions, z_dim)

    def prior_forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.prior(s)

    def recognition_forward(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.recognition(s, a)


class MainQNetwork(nn.Module):
    def __init__(self, s_dim: int, z_dim: int, num_actions: int):
        super().__init__()
        in_dim = s_dim + z_dim
        self.fc1 = nn.Linear(in_dim, 109)
        self.fc2 = nn.Linear(109, 85)
        self.fc3 = nn.Linear(85, 50)
        self.fc4 = nn.Linear(50, 20)
        self.fc_out = nn.Linear(20, num_actions)
        self.act = nn.Softplus()

    def forward(self, z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, s], dim=-1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        x = self.act(self.fc4(x))
        q_values = self.fc_out(x)
        return q_values


class TargetQNetwork(MainQNetwork):
    pass


class Decoder(nn.Module):
    """Holds both the main and target Q-networks."""

    def __init__(self, s_dim: int, z_dim: int, num_actions: int):
        super().__init__()
        self.main_q = MainQNetwork(s_dim, z_dim, num_actions)
        self.target_q = TargetQNetwork(s_dim, z_dim, num_actions)

    def forward(self, z: torch.Tensor, s: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        net = self.target_q if use_target else self.main_q
        return net(z, s)


class ValueNetwork(nn.Module):
    """Composite value stack (Encoder + Decoder) mirroring the paper's terminology."""

    def __init__(self, s_dim: int, z_dim: int, num_actions: int):
        super().__init__()
        self.encoder = Encoder(s_dim, num_actions, z_dim)
        self.decoder = Decoder(s_dim, z_dim, num_actions)

    def forward(self, z: torch.Tensor, s: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        return self.decoder(z, s, use_target=use_target)


class GenerationNetwork(nn.Module):
    def __init__(self, z_dim: int, num_actions: int, s_dim: int):
        super().__init__()
        self.num_actions = num_actions
        in_dim = z_dim + num_actions
        self.fc1 = nn.Linear(in_dim, 32)
        self.fc2 = nn.Linear(32, 64)
        self.fc3 = nn.Linear(64, 96)
        self.fc4 = nn.Linear(96, s_dim)
        self.act = nn.Softplus()

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if a.dim() == 1 or (a.dim() == 2 and a.shape[1] == 1):
            a_onehot = to_one_hot(a, self.num_actions)
        else:
            a_onehot = a
        x = torch.cat([z, a_onehot], dim=-1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        s_recon = self.fc4(x)
        return s_recon


class DCIDSModelFactory:
    def __init__(self, cfg):
        self.s_dim = cfg.state_dim
        self.z_dim = cfg.latent_dim
        self.num_actions = cfg.num_actions
        logger.info(
            "Initializing models with s_dim=%s, z_dim=%s, num_actions=%s",
            self.s_dim,
            self.z_dim,
            self.num_actions,
        )

    def create_value_network(self) -> ValueNetwork:
        return ValueNetwork(self.s_dim, self.z_dim, self.num_actions)

    def create_generation_network(self) -> GenerationNetwork:
        return GenerationNetwork(self.z_dim, self.num_actions, self.s_dim)
