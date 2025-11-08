import gymnasium as gym
import torch
import numpy as np
import os
import logging
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)

class IIoTIntrusionEnv(gym.Env):
    """
    Implements the MDP for IIoT Intrusion Detection as described in the paper.
    - Environment = Training sample pool
    - State (s) = Traffic feature
    - Action (a) = Predicted label
    - Reward (r) = +1 if a == a_T, -1 otherwise (Eq. 6)
    - Transition = Independent of action, follows the sampled order
    """
    def __init__(self, processed_data_path: str, steps_per_episode: int):
        super().__init__()
        
        # Load processed data
        if not os.path.exists(processed_data_path):
            logger.error(f"Processed data not found at {processed_data_path}. Run preprocess first.")
            raise FileNotFoundError(f"Data not found: {processed_data_path}")
            
        data = torch.load(processed_data_path)
        self.all_features_s = data['features']
        self.all_labels_a_t = data['labels']
        
        self.num_total_samples = self.all_features_s.shape[0]
        self.feature_dim = self.all_features_s.shape[1]
        self.num_actions_nt = len(torch.unique(self.all_labels_a_t))
        
        self.steps_per_episode = steps_per_episode
        self._warned_sampling_with_replacement = False
        
        # Define Gym spaces
        self.action_space = gym.spaces.Discrete(self.num_actions_nt)
        # Features are scaled 0-1 by MinMaxScaler (Eq. 22)
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(self.feature_dim,), dtype=np.float32
        )
        
        self.episode_indices = []
        self.current_step = 0
        logger.info(f"Initialized IIoT Env: {self.num_total_samples} samples, {self.feature_dim} features, {self.num_actions_nt} actions.")

    def _sample_episode_data(self):
        """
        Implements the "Random Sampling Mechanism".
        Samples 'steps_per_episode' (e.g., 100) indices from the dataset.
        """
        replace = self.num_total_samples < self.steps_per_episode
        if replace and not self._warned_sampling_with_replacement:
            logger.warning(
                "Dataset has fewer samples (%d) than steps_per_episode (%d); "
                "sampling will use replacement within an episode.",
                self.num_total_samples,
                self.steps_per_episode,
            )
            self._warned_sampling_with_replacement = True
        self.episode_indices = np.random.choice(
            self.num_total_samples, self.steps_per_episode, replace=replace
        )
        self.current_step = 0

    def reset(self, seed: int | None = None, options: dict | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment by sampling a new episode."""
        super().reset(seed=seed)
        self._sample_episode_data()
        
        initial_state_s = self._get_current_state()
        # Get info for the *initial* state (step 0)
        info = {"true_label": self._get_current_true_label()} 
        return initial_state_s, info

    def step(self, action_a_t: int):
        """
        Executes one step in the environment (Algorithm 1, line 13).
        1. Calculates reward (Eq. 6) based on the action.
        2. Transitions to the next state in the sampled list.
        """
        # 1. Get true label for the CURRENT state (s_t)
        true_label_a_t = self._get_current_true_label()
        
        # 2. Calculate reward (Eq. 6)
        reward_r = 1.0 if action_a_t == true_label_a_t else -1.0
        
        # 3. *** FIX: Create the info dict HERE, using the label for s_t ***
        info = {"true_label": int(true_label_a_t)}
        
        # 4. Increment step to t+1
        self.current_step += 1
        
        # 5. Check for termination
        terminated = self.current_step >= self.steps_per_episode
        truncated = False
        
        # 6. Get the NEXT state (s_{t+1})
        next_state_s = self._get_current_state() if not terminated else np.zeros(
            self.observation_space.shape, dtype=np.float32
        )
        
        # 7. Return the tuple. The info dict now correctly contains
        #    the true label for the *original* state_s.
        return next_state_s, reward_r, terminated, truncated, info


    def _get_current_state(self) -> np.ndarray:
        """Gets the feature vector 's' for the current step."""
        idx = self.episode_indices[self.current_step]
        return self.all_features_s[idx].numpy()

    def _get_current_true_label(self) -> int:
        """Gets the true label 'a_T' for the current step."""
        idx = self.episode_indices[self.current_step]
        return self.all_labels_a_t[idx].item()

    # The _get_info method is no longer needed as the logic is
    # correctly placed in the step() function.
    # def _get_info(self) -> Dict[str, Any]: ... (REMOVED)
