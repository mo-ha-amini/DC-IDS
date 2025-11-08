import torch
import numpy as np
import random
from collections import deque, namedtuple
from typing import Tuple

Experience = namedtuple(
    'Experience',
    (
        'state_s',
        'action_a_t',
        'reward_r',
        'next_state_s',
        'done',
        'true_action_a_t',
    ),
)

class ExperienceReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state_s, action_a_t, reward_r, next_state_s, done, true_action_a_t):
        self.buffer.append(
            Experience(state_s, action_a_t, reward_r, next_state_s, done, true_action_a_t)
        )

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
        batch = random.sample(self.buffer, batch_size)
        states_s, actions_a_t, rewards_r, next_states_s, dones, true_actions_a_t = zip(*batch)
        states_s = torch.tensor(np.array(states_s), dtype=torch.float32, device=device)
        actions_a_t = torch.tensor(np.array(actions_a_t), dtype=torch.int64, device=device).unsqueeze(1)
        rewards_r = torch.tensor(np.array(rewards_r), dtype=torch.float32, device=device).unsqueeze(1)
        next_states_s = torch.tensor(np.array(next_states_s), dtype=torch.float32, device=device)
        dones = torch.tensor(np.array(dones), dtype=torch.float32, device=device).unsqueeze(1)
        true_actions_a_t = torch.tensor(np.array(true_actions_a_t), dtype=torch.int64, device=device).unsqueeze(1)
        if states_s.dim() == 3 and states_s.shape[1] == 1:
            states_s = states_s.squeeze(1)
        if next_states_s.dim() == 3 and next_states_s.shape[1] == 1:
            next_states_s = next_states_s.squeeze(1)
        return states_s, actions_a_t, rewards_r, next_states_s, dones, true_actions_a_t

    def __len__(self) -> int:
        return len(self.buffer)
