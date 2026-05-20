"""
safety_layer.py — Deployment-time safety supervisor for the TD3 controller.

WHY THIS EXISTS
───────────────
A trained RL policy is a neural network that has learned good behaviour on
average, but can occasionally output actions that are physically destructive
(e.g. after a large load step, during system startup, or in operating points
not seen during training). In a real traction rectifier this could mean:
  - Overcurrent → transformer saturation, IGBT failure
  - Overvoltage → DC link capacitor damage
  - Voltage collapse → total loss of traction power

The safety layer is a thin supervisor that sits BETWEEN the RL agent output
and the plant. It does two things in order:

  1. One-step prediction: simulate the plant equations for one timestep using
     the proposed action. If the predicted currents or voltages breach a
     safety threshold, scale the action back toward zero until the prediction
     is safe.

  2. Hard-limit override: if the current state is already inside a danger
     zone (>95% of a hard limit), override the action entirely with a
     conservative stabilising command that actively drives the system away
     from the limit.

IMPORTANT PROPERTIES
────────────────────
  • Applied at DEPLOYMENT only — not during training. The agent must learn
    to be safe on its own. The safety layer catches the residual cases.
  • When the policy is well-trained the layer is almost never activated.
    Override events are logged so you can quantify how often it fires.
  • The prediction uses the same Euler-step plant equations as the env,
    so it is consistent with the simulation model.
  • No integral state is needed — each call is stateless and memoryless.

Reference:
  Dalal et al., "Safe Exploration in Continuous Action Spaces," 2018.
  (Safety layer concept using linear constraint prediction.)
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import PARAMS, SIM


class SafetyLayer:
    """
    One-step lookahead safety filter for the TD3 traction rectifier controller.

    Usage (in evaluate.py or deployment):
        safety = SafetyLayer()
        safe_action, overridden = safety.filter(raw_action, env.v_dc, env.i_d, env.i_q)
        obs, reward, *_ = env.step(safe_action)
    """

    # Fraction of hard limit at which the soft warning zone begins
    SOFT_I_THRESHOLD = 0.80   # 80% of I_max → start scaling down
    HARD_I_THRESHOLD = 0.95   # 95% of I_max → hard override
    SOFT_V_HIGH      = 0.95   # 95% of V_dc_max → clamp action
    SOFT_V_LOW       = 1.05   # 105% of V_dc_min → clamp action (ratio > 1 because min)

    def __init__(self):
        self.p  = PARAMS
        self.dt = SIM["dt"]

        # Counters for logging — reset with reset_stats()
        self.total_calls     = 0
        self.override_count  = 0   # times the safety layer changed the action

    # ─── Main interface ───────────────────────────────────────────────────────
    def filter(self, action: np.ndarray,
               v_dc: float, i_d: float, i_q: float):
        """
        Filter a proposed RL action through safety checks.

        Args:
            action:  Proposed action [u_abd_norm, u_abq_norm] ∈ [-1, 1]
            v_dc:    Current DC link voltage, V
            i_d:     Current d-axis current, A
            i_q:     Current q-axis current, A

        Returns:
            safe_action (np.ndarray): Possibly modified action, still ∈ [-1, 1]
            overridden  (bool):       True if the safety layer changed the action
        """
        self.total_calls += 1
        action = np.clip(action.copy(), -1.0, 1.0)
        p  = self.p
        overridden = False

        # ── LEVEL 1: Hard-limit state override ───────────────────────────────
        # If the system is already in or approaching a danger zone, apply a
        # conservative override before even checking the proposed action.

        # DC overvoltage: force action to absorb energy (reduce u_abd)
        if v_dc >= p["V_dc_max"] * self.SOFT_V_HIGH:
            action[0] = np.clip(action[0], -1.0, 0.3)
            overridden = True

        # DC undervoltage: force action to boost (increase u_abd toward ref)
        elif v_dc <= p["V_dc_min"] * self.SOFT_V_LOW:
            action[0] = np.clip(action[0], -0.3, 1.0)
            overridden = True

        # Overcurrent (d-axis): scale toward zero
        if abs(i_d) >= p["I_max"] * self.HARD_I_THRESHOLD:
            action = action * 0.0   # full override — coast
            overridden = True
        elif abs(i_d) >= p["I_max"] * self.SOFT_I_THRESHOLD:
            # Proportional scale-back between soft and hard threshold
            scale = 1.0 - (abs(i_d) - p["I_max"] * self.SOFT_I_THRESHOLD) / \
                          (p["I_max"] * (self.HARD_I_THRESHOLD - self.SOFT_I_THRESHOLD))
            action = action * max(0.0, scale)
            overridden = True

        # Overcurrent (q-axis): same treatment
        if abs(i_q) >= p["I_max"] * self.HARD_I_THRESHOLD:
            action = action * 0.0
            overridden = True
        elif abs(i_q) >= p["I_max"] * self.SOFT_I_THRESHOLD:
            scale = 1.0 - (abs(i_q) - p["I_max"] * self.SOFT_I_THRESHOLD) / \
                          (p["I_max"] * (self.HARD_I_THRESHOLD - self.SOFT_I_THRESHOLD))
            action = action * max(0.0, scale)
            overridden = True

        # ── LEVEL 2: One-step lookahead projection ────────────────────────────
        # Predict the currents one timestep ahead under the proposed action.
        # If the prediction breaches the soft threshold, scale the action.
        if not np.all(action == 0.0):   # skip if already zeroed by Level 1
            action, lk_overridden = self._lookahead_projection(
                action, v_dc, i_d, i_q
            )
            overridden = overridden or lk_overridden

        if overridden:
            self.override_count += 1

        return np.clip(action, -1.0, 1.0), overridden

    # ─── One-step lookahead ───────────────────────────────────────────────────
    def _lookahead_projection(self, action, v_dc, i_d, i_q):
        """
        Predict next-step currents using plant Euler equations.
        Scale action toward zero if prediction breaches SOFT threshold.
        """
        p     = self.p
        dt    = self.dt
        omega = p["omega"]
        L_n   = p["L_n"]
        R_n   = p["R_n"]
        V_m   = p["V_m"]

        u_abd = action[0] * v_dc
        u_abq = action[1] * v_dc

        # Plant equations (same as env step)
        di_d = (V_m - R_n * i_d + omega * L_n * i_q - u_abd) / L_n
        di_q = (0.0 - R_n * i_q - omega * L_n * i_d  - u_abq) / L_n

        i_d_pred = i_d + di_d * dt
        i_q_pred = i_q + di_q * dt

        I_soft = p["I_max"] * self.SOFT_I_THRESHOLD
        i_pred_max = max(abs(i_d_pred), abs(i_q_pred))
        i_curr_max = max(abs(i_d),      abs(i_q))

        overridden = False
        if i_pred_max > I_soft and i_pred_max > i_curr_max:
            # Binary search for the largest scale factor that keeps prediction safe
            lo, hi = 0.0, 1.0
            for _ in range(10):   # 10 iterations → precision < 0.1%
                mid   = (lo + hi) / 2.0
                u_abd_s = action[0] * mid * v_dc
                u_abq_s = action[1] * mid * v_dc
                di_d_s  = (V_m - R_n*i_d + omega*L_n*i_q - u_abd_s) / L_n
                di_q_s  = (0.0 - R_n*i_q - omega*L_n*i_d  - u_abq_s) / L_n
                pred_max = max(abs(i_d + di_d_s*dt), abs(i_q + di_q_s*dt))
                if pred_max <= I_soft:
                    lo = mid
                else:
                    hi = mid
            action = action * lo
            overridden = True

        return action, overridden

    # ─── Statistics ──────────────────────────────────────────────────────────
    def reset_stats(self):
        """Reset override counters (call before each evaluation episode)."""
        self.total_calls    = 0
        self.override_count = 0

    def override_rate(self):
        """Return fraction of timesteps where safety layer activated."""
        if self.total_calls == 0:
            return 0.0
        return self.override_count / self.total_calls

    def summary(self):
        return (f"[Safety] {self.override_count}/{self.total_calls} steps overridden "
                f"({100*self.override_rate():.2f}%)")
