"""
td3_agent.py — Twin Delayed Deep Deterministic Policy Gradient (TD3) agent.

TD3 improves on DDPG by introducing three key tricks:
  1. Twin Critics: Two independent Q-networks; use min(Q1, Q2) as target
     → prevents Q-value overestimation (which causes broken policies in DDPG)
  2. Delayed Policy Update: Actor updated every `policy_delay` critic steps
     → reduces variance in actor updates; critics stabilise before actor trains
  3. Target Policy Smoothing: Add clipped noise to target actions
     → prevents exploitation of sharp Q-function peaks (better generalisation)

Reference:
  Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic
  Methods," ICML 2018. (Original TD3 paper)

  Tang et al., "Research on vehicle rectifier control strategy based on
  reinforcement learning," CIYCEE 2023. (TD3 applied to traction rectifier)
"""

import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import Actor, Critic
from .replay_buffer import ReplayBuffer
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import TD3 as TD3_CFG, TRAIN


class TD3Agent:
    """
    TD3 agent that replaces the conventional PI controller in a traction rectifier.

    Usage:
        agent = TD3Agent()
        action = agent.select_action(obs)          # during episode
        agent.train(replay_buffer)                 # after collecting samples
        agent.save("results/models/td3_best")      # save checkpoint
        agent.load("results/models/td3_best")      # load checkpoint
    """

    def __init__(
        self,
        state_dim:   int = 4,
        action_dim:  int = 2,
        device:      str = None,
    ):
        """
        Args:
            state_dim:   Number of state variables (4 in our formulation)
            action_dim:  Number of action variables (2: u_abd_norm, u_abq_norm)
            device:      'cuda' if GPU available, else 'cpu'
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        print(f"[TD3] Using device: {self.device}")

        # Hyperparameters
        self.gamma        = TD3_CFG["gamma"]
        self.tau          = TD3_CFG["tau"]
        self.policy_noise = TD3_CFG["policy_noise"]
        self.noise_clip   = TD3_CFG["noise_clip"]
        self.policy_delay = TD3_CFG["policy_delay"]
        hidden_dim        = TD3_CFG["hidden_dim"]

        # ── Actor (policy network) ─────────────────────────────────────────
        self.actor        = Actor(state_dim, action_dim, hidden_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_opt    = torch.optim.Adam(self.actor.parameters(), lr=TD3_CFG["lr_actor"])

        # ── Critics (two Q-networks) ───────────────────────────────────────
        self.critic1        = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic1_opt    = torch.optim.Adam(self.critic1.parameters(), lr=TD3_CFG["lr_critic"])

        self.critic2        = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic2_target = copy.deepcopy(self.critic2)
        self.critic2_opt    = torch.optim.Adam(self.critic2.parameters(), lr=TD3_CFG["lr_critic"])

        # Training step counter (for delayed policy updates)
        self.total_it = 0

        # Runtime exploration noise override.
        # Set via override_explore_noise() from train.py's noise-decay schedule.
        # When None, falls back to TD3_CFG["explore_noise"].
        self._explore_noise_override: float = None

        # Logging
        self.train_log = {
            "critic_loss": [],
            "actor_loss":  [],
            "q_mean":      [],
        }

    # ─── Action selection ─────────────────────────────────────────────────────
    def select_action(self, state: np.ndarray, noise: bool = True) -> np.ndarray:
        """
        Select an action using the current policy.

        Args:
            state: Normalised state observation (4,)
            noise: If True, add Gaussian exploration noise (training only)

        Returns:
            action: Clipped normalised action (2,) in [-1, 1]
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action = self.actor(state_t).cpu().numpy()[0]

        if noise:
            # Use override if set (noise decay schedule from train.py),
            # otherwise fall back to the config default.
            sigma = (self._explore_noise_override
                     if self._explore_noise_override is not None
                     else TD3_CFG["explore_noise"])
            action = action + np.random.normal(0, sigma, size=action.shape)

        return np.clip(action, -1.0, 1.0)

    def override_explore_noise(self, sigma: float) -> None:
        """
        Override the exploration noise std for the next select_action() call(s).

        Called from train.py's noise decay schedule to linearly decrease
        exploration noise from explore_noise → explore_noise_final.
        Set to None to revert to the config default.
        """
        self._explore_noise_override = sigma

    # ─── Training update ──────────────────────────────────────────────────────
    def train(self, replay_buffer: ReplayBuffer, batch_size: int = None) -> dict:
        """
        Perform one TD3 update step:
          1. Sample mini-batch
          2. Compute target Q-value (with target policy smoothing)
          3. Update both critics
          4. Every `policy_delay` steps, update actor and soft-update targets

        Args:
            replay_buffer: ReplayBuffer instance with sufficient transitions
            batch_size:    Mini-batch size (uses config default if None)

        Returns:
            dict with 'critic_loss' (and 'actor_loss' on actor update steps)
        """
        if batch_size is None:
            batch_size = TD3_CFG["batch_size"]

        self.total_it += 1
        batch = replay_buffer.sample(batch_size)

        state      = batch["state"]
        action     = batch["action"]
        reward     = batch["reward"]
        next_state = batch["next_state"]
        done       = batch["done"]

        # ── Trick 3: Target policy smoothing ──────────────────────────────
        # Add clipped noise to target actions → smooths the Q-function
        with torch.no_grad():
            noise = (
                torch.randn_like(action) * self.policy_noise
            ).clamp(-self.noise_clip, self.noise_clip)

            next_action = (self.actor_target(next_state) + noise).clamp(-1.0, 1.0)

            # ── Trick 1: Twin critics — use min Q-value as target ─────────
            q1_next = self.critic1_target(next_state, next_action)
            q2_next = self.critic2_target(next_state, next_action)
            q_target = reward + self.gamma * (1.0 - done) * torch.min(q1_next, q2_next)

        # ── Update Critic 1 ───────────────────────────────────────────────
        q1_pred = self.critic1(state, action)
        critic1_loss = F.mse_loss(q1_pred, q_target)

        self.critic1_opt.zero_grad()
        critic1_loss.backward()
        # Gradient clipping prevents a single bad batch from corrupting weights.
        # Without this, a reward spike can blow up Q-value gradients by 1000×,
        # destroying the learned policy in one update (the "catastrophic collapse"
        # seen as sudden reward spikes in the training log).
        nn.utils.clip_grad_norm_(self.critic1.parameters(), max_norm=1.0)
        self.critic1_opt.step()

        # ── Update Critic 2 ───────────────────────────────────────────────
        q2_pred = self.critic2(state, action)
        critic2_loss = F.mse_loss(q2_pred, q_target)

        self.critic2_opt.zero_grad()
        critic2_loss.backward()
        nn.utils.clip_grad_norm_(self.critic2.parameters(), max_norm=1.0)
        self.critic2_opt.step()

        combined_critic_loss = (critic1_loss + critic2_loss).item() / 2.0
        self.train_log["critic_loss"].append(combined_critic_loss)
        self.train_log["q_mean"].append(q1_pred.mean().item())

        log = {"critic_loss": combined_critic_loss}

        # ── Trick 2: Delayed policy update ───────────────────────────────
        if self.total_it % self.policy_delay == 0:
            # Actor loss: maximize Q1(s, π(s)) → minimise negative Q1
            actor_loss = -self.critic1(state, self.actor(state)).mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_opt.step()

            # ── Soft update all target networks ───────────────────────────
            # θ_target ← τ·θ + (1-τ)·θ_target  (Polyak averaging)
            self._soft_update(self.actor,   self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)

            self.train_log["actor_loss"].append(actor_loss.item())
            log["actor_loss"] = actor_loss.item()

        return log

    # ─── Soft update (Polyak averaging) ──────────────────────────────────────
    def _soft_update(self, source: nn.Module, target: nn.Module):
        """θ_target ← τ·θ_source + (1-τ)·θ_target"""
        for src_p, tgt_p in zip(source.parameters(), target.parameters()):
            tgt_p.data.copy_(self.tau * src_p.data + (1.0 - self.tau) * tgt_p.data)

    # ─── Save / Load ──────────────────────────────────────────────────────────
    def save(self, path: str):
        """Save all network weights to disk."""
        os.makedirs(path, exist_ok=True)
        torch.save(self.actor.state_dict(),   f"{path}/actor.pth")
        torch.save(self.critic1.state_dict(), f"{path}/critic1.pth")
        torch.save(self.critic2.state_dict(), f"{path}/critic2.pth")
        print(f"[TD3] Model saved to {path}/")

    def load(self, path: str):
        """Load network weights from disk."""
        self.actor.load_state_dict(
            torch.load(f"{path}/actor.pth", map_location=self.device))
        self.critic1.load_state_dict(
            torch.load(f"{path}/critic1.pth", map_location=self.device))
        self.critic2.load_state_dict(
            torch.load(f"{path}/critic2.pth", map_location=self.device))
        # Also update targets
        self.actor_target   = copy.deepcopy(self.actor)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)
        print(f"[TD3] Model loaded from {path}/")

    def get_network_summary(self) -> dict:
        """Return a summary of network architectures and parameter counts."""
        def count_params(model):
            return sum(p.numel() for p in model.parameters())
        return {
            "actor_params":  count_params(self.actor),
            "critic1_params": count_params(self.critic1),
            "critic2_params": count_params(self.critic2),
            "actor_arch": str(self.actor),
        }
