"""
pi_baseline.py — Cascade PI controller for the single-phase traction rectifier.

This implements the traditional dq-frame PI controller used in CRH5 trains
as the baseline to compare against the TD3 agent.

Control structure:
  Outer loop (voltage): error = V_dc_ref - V_dc → outputs i_d_ref
  Inner loop D-axis:    error = i_d_ref - i_d   → outputs u_abd
  Inner loop Q-axis:    error = 0 - i_q          → outputs u_abq

With cross-coupling feedforward compensation to decouple d and q axes.

Reference:
  Tasiu et al., "Review of Recent Control Strategies for the Traction
  Converters in High-Speed Train," IEEE TTE 2022, Fig. 8-9.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import PARAMS, PI as PI_CFG, SIM


class PIController:
    """
    Single PI controller block with anti-windup.

    u = Kp * e + Ki * integral(e)
    Anti-windup: integral is clamped to prevent accumulation during saturation.
    """

    def __init__(self, Kp: float, Ki: float, output_min: float = -np.inf,
                 output_max: float = np.inf, integral_limit: float = 1e6):
        self.Kp = Kp
        self.Ki = Ki
        self.output_min = output_min
        self.output_max = output_max
        self.integral_limit = integral_limit
        self._integral = 0.0

    def update(self, error: float, dt: float) -> float:
        """
        Args:
            error: Current tracking error (reference - measured)
            dt:    Time step, s

        Returns:
            Control output (clipped to [output_min, output_max])
        """
        # Integrate error (with anti-windup clamping)
        self._integral += error * dt
        self._integral = np.clip(self._integral,
                                  -self.integral_limit, self.integral_limit)

        output = self.Kp * error + self.Ki * self._integral
        return np.clip(output, self.output_min, self.output_max)

    def reset(self):
        self._integral = 0.0


class CascadePIController:
    """
    Full cascade PI controller for single-phase traction rectifier.

    Implements the standard dq-frame cascade control structure used in
    CRH-series EMUs, as described in Tasiu et al. (2022).

    The interface is designed to match the TD3Agent.select_action() signature
    for easy drop-in replacement in the evaluate.py comparison script.
    """

    def __init__(self):
        p = PARAMS
        cfg = PI_CFG
        dt = SIM["dt"]
        self.dt = dt
        self.p = p

        # Outer voltage loop: V_dc_ref → i_d_ref
        self.voltage_pi = PIController(
            Kp=cfg["Kp_v"],
            Ki=cfg["Ki_v"],
            output_min=-cfg["i_d_max"],
            output_max=cfg["i_d_max"],
            integral_limit=cfg["i_d_max"] * 10,
        )

        # Inner d-axis current loop: i_d_ref → u_abd (normalised)
        self.id_pi = PIController(
            Kp=cfg["Kp_id"],
            Ki=cfg["Ki_id"],
            output_min=-1.0,
            output_max=1.0,
            integral_limit=10.0,
        )

        # Inner q-axis current loop: 0 → u_abq (normalised)
        self.iq_pi = PIController(
            Kp=cfg["Kp_iq"],
            Ki=cfg["Ki_iq"],
            output_min=-1.0,
            output_max=1.0,
            integral_limit=10.0,
        )

        # Store last i_d, i_q for feedforward decoupling
        self._i_d = 0.0
        self._i_q = 0.0
        self._v_dc = p["V_dc_ref"]

    def reset(self):
        """Reset all PI integrators (call at start of each episode)."""
        self.voltage_pi.reset()
        self.id_pi.reset()
        self.iq_pi.reset()
        self._i_d = 0.0
        self._i_q = 0.0
        self._v_dc = self.p["V_dc_ref"]

    def select_action(self, obs=None, i_d=None, i_q=None, v_dc=None, noise=False):
        """
        Compute PI control action with CORRECT boost rectifier physics.
        """
        p = self.p
        cfg = self.cfg if hasattr(self, 'cfg') else PI_CFG
        omega = p["omega"]
        L_n = p["L_n"]
        dt = self.dt

        # Use stored values if not provided
        if i_d is None: i_d = self._i_d
        if i_q is None: i_q = self._i_q
        if v_dc is None: v_dc = self._v_dc

        # ── Outer voltage loop ─────────────────────────────────────────────
        # Error = Reference - Measured
        v_err = p["V_dc_ref"] - v_dc
        i_d_ref = self.voltage_pi.update(v_err, dt)
        i_d_ref = np.clip(i_d_ref, -cfg["i_d_max"], cfg["i_d_max"])

        # ── Inner d-axis current loop ─────────────────────────────────────
        # Error = Reference - Measured
        id_err = i_d_ref - i_d
        u_abd_pi = self.id_pi.update(id_err, dt)
        
        # CORRECT boost rectifier equation for Convention B (single-phase H-bridge):
        #     L·di_d/dt = V_m − R·i_d + ω·L·i_q − u_abd
        # Steady-state feedforward that cancels the +ω·L·i_q cross-coupling term:
        #     u_abd = V_m + ω·L·i_q − u_abd_pi  (PLUS sign on ff_d)
        # BUG FIX (2026-05-04): previous MINUS sign was copied from a paper with
        # opposite convention — it injected ≈2×ω·L·i_q the wrong way during
        # transients (≈339V at i_q=100A), biasing every TD3-vs-PI comparison
        # in TD3's favour.  Zero effect at unity-PF steady state (i_q=0).
        ff_grid = p["V_m"] / (v_dc + 1e-6)
        ff_d = +omega * L_n * i_q / (v_dc + 1e-6)  # ← PLUS sign (corrected)

        u_abd_norm = np.clip(ff_grid + ff_d - u_abd_pi, -1.0, 1.0)

        # ── Inner q-axis current loop ─────────────────────────────────────
        # Error = Reference (0) - Measured
        iq_err = 0 - i_q
        u_abq_pi = self.iq_pi.update(iq_err, dt)
        
        # CORRECT q-axis equation:
        # u_abq = -ωL*i_d - u_abq_pi
        ff_q = -omega * L_n * i_d / (v_dc + 1e-6)
        
        u_abq_norm = np.clip(ff_q - u_abq_pi, -1.0, 1.0)  # ← MINUS PI

        # Update stored states
        self._i_d = i_d
        self._i_q = i_q
        self._v_dc = v_dc

        return np.array([u_abd_norm, u_abq_norm], dtype=np.float32)
