"""
replay_buffer.py — Experience replay buffer for TD3.

The replay buffer stores past (state, action, reward, next_state, done)
transitions and provides random mini-batch sampling for training.

Why replay buffer?
  - Breaks temporal correlation between consecutive samples.
  - Allows each transition to be replayed (learned from) multiple times.
  - Makes gradient updates more stable.
"""

import numpy as np
import torch


class ReplayBuffer:
    """
    Fixed-size circular replay buffer using pre-allocated NumPy arrays.
    This is memory-efficient — no Python list growth overhead.
    """

    def __init__(self, state_dim: int, action_dim: int, max_size: int, device: str = "cpu"):
        """
        Args:
            state_dim:  Dimension of state observations
            action_dim: Dimension of actions
            max_size:   Maximum number of transitions to store
            device:     PyTorch device for sampled batches ("cpu" or "cuda")
        """
        self.max_size = int(max_size)
        self.device = torch.device(device)
        self.ptr = 0       # Write pointer
        self.size = 0      # Current number of stored transitions

        # Pre-allocate storage (float32 for GPU efficiency)
        self.states      = np.zeros((self.max_size, state_dim),  dtype=np.float32)
        self.actions     = np.zeros((self.max_size, action_dim), dtype=np.float32)
        self.rewards     = np.zeros((self.max_size, 1),          dtype=np.float32)
        self.next_states = np.zeros((self.max_size, state_dim),  dtype=np.float32)
        self.dones       = np.zeros((self.max_size, 1),          dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        """
        Store one transition. Overwrites oldest transition if buffer is full.

        Args:
            state, next_state: np.array of shape (state_dim,)
            action:            np.array of shape (action_dim,)
            reward:            float
            done:              bool (True if episode ended)
        """
        self.states[self.ptr]      = state
        self.actions[self.ptr]     = action
        self.rewards[self.ptr]     = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr]       = float(done)

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int):
        """
        Sample a random mini-batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Dictionary of PyTorch tensors on self.device
        """
        idx = np.random.randint(0, self.size, size=batch_size)

        return {
            "state":      torch.FloatTensor(self.states[idx]).to(self.device),
            "action":     torch.FloatTensor(self.actions[idx]).to(self.device),
            "reward":     torch.FloatTensor(self.rewards[idx]).to(self.device),
            "next_state": torch.FloatTensor(self.next_states[idx]).to(self.device),
            "done":       torch.FloatTensor(self.dones[idx]).to(self.device),
        }

    def __len__(self):
        return self.size
