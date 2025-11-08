import numpy as np
import torch
import random
from dcids.models import ValueNetwork, PriorNetwork
from dcids.utils import reparameterization_trick

class EpsilonScheduler:
    def __init__(self, cfg):
        self.epsilon = cfg.epsilon_start
        self.min_epsilon = cfg.epsilon_end
        self.decay_rate = cfg.epsilon_decay_rate
    def get_epsilon(self) -> float:
        return self.epsilon
    def step(self):
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.decay_rate
        else:
            self.epsilon = self.min_epsilon

class EpsilonGreedyPolicy:
    def __init__(self, prior_net, q_net, num_actions, device):
        self.prior_net = prior_net
        self.q_net = q_net
        self.num_actions = num_actions
        self.device = device

    @torch.no_grad()
    def select_action(self, state_np, epsilon: float):
        state = torch.tensor(state_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        epsilon = max(0.0, min(1.0, float(epsilon)))
        mu_p, _ = self.prior_net(state)
        q = self.q_net(mu_p, state)
        greedy_action = int(q.argmax(dim=1).item())
        if self.num_actions == 1:
            return greedy_action
        if random.random() < epsilon:
            # Standard epsilon-greedy: choose uniformly among all actions
            # return random.randrange(self.num_actions)
            exploratory_actions = list(range(self.num_actions))
            exploratory_actions.pop(greedy_action)
            return random.choice(exploratory_actions)
        return greedy_action
