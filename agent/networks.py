"""
networks.py — Actor and Critic neural networks for TD3.

Architecture (from Tang et al., 2023 and standard TD3 practice):
  Actor:  state(4) → Linear(256) → ReLU → Linear(256) → ReLU → Linear(2) → Tanh
  Critic: [state(4) ‖ action(2)] → Linear(256) → ReLU → Linear(256) → ReLU → Linear(1)

The Tanh output of the Actor ensures actions are always in [-1, 1],
matching the normalised modulation voltage range of the converter.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    """
    Policy network: maps state → action.
    Outputs are squashed to [-1, 1] by Tanh, representing normalised
    dq modulation voltages [u_abd_norm, u_abq_norm].
    """

    def __init__(self, state_dim: int = 4, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()   # constrains output to [-1, 1]
        )
        self._init_weights()

    def _init_weights(self):
        """
        Initialise weights using Xavier uniform (good for ReLU networks).
        Final layer uses small uniform init to start near zero output.
        """
        for m in self.net[:-2]:  # all layers except final Tanh
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Small output weights → agent starts with near-zero actions
        final_linear = self.net[-2]
        nn.init.uniform_(final_linear.weight, -3e-3, 3e-3)
        nn.init.zeros_(final_linear.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class Critic(nn.Module):
    """
    Q-value network: maps (state, action) → scalar Q-value.
    TD3 uses TWO independent Critic networks to combat Q-overestimation.
    This class implements ONE critic; we instantiate two in the TD3 agent.
    """

    def __init__(self, state_dim: int = 4, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        # Critic takes concatenated [state, action] as input
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)   # scalar Q-value
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state:  Tensor of shape (batch, state_dim)
            action: Tensor of shape (batch, action_dim)
        Returns:
            Q-values: Tensor of shape (batch, 1)
        """
        x = torch.cat([state, action], dim=-1)
        return self.net(x)
