"""
traction_rectifier_env.py — OpenAI Gym environment for a single-phase
traction rectifier, modelled in the dq rotating reference frame.

System (CRH5-style single-phase PWM rectifier)
───────────────────────────────────────────────
State equations in dq frame (from Tang et al., CIYCEE 2023, Eq. 1-3):

    L_n · (di_nd/dt) = u_nd - R_n·i_nd + ω·L_n·i_nq - u_abd
    L_n · (di_nq/dt) = u_nq - R_n·i_nq - ω·L_n·i_nd - u_abq
    C_d · (du_dc/dt) = i_dc - u_dc / R_d

where:
    i_nd, i_nq  — dq components of AC input current
    u_nd = V_m  — d-axis grid voltage (grid aligned, q-component = 0)
    u_nq = 0    — q-axis grid voltage
    u_abd, u_abq — dq components of converter output voltage (CONTROL INPUT)
    i_dc        — average DC current = (u_abd·i_nd + u_abq·i_nq) / (2·u_dc)
    u_dc        — DC link voltage (regulated to V_dc_ref)
    R_d         — load resistance (randomised each episode for generalisation)

RL Agent Interface
──────────────────
State  (observation): [V_dc_err_norm, ∫V_dc_err_norm, i_q_err_norm, ∫i_q_err_norm, i_d_norm]
Action:               [u_abd_norm, u_abq_norm]  ∈ [-1, 1]
Reward:               r = -(Q1·V_dc_err² + Q2·i_q_err²) - penalty·d

All state signals are normalised to [-1, 1] using known physical bounds.

BUG FIX (state dimension 4→5): i_d added as the 5th state.
──────────────────────────────────────────────────────────
The q-axis ODE contains the coupling term  −ω·L_n·i_d  (≈ 82V at nominal load).
After a load step i_d spikes to 70-100A, making the coupling jump to 110-157V.
Without observing i_d the actor cannot set u_abq to cancel this coupling, so i_q
drifts unboundedly — which is exactly what the training log shows post-curriculum
(iq_err grows from 22A to 268A while V_err stays roughly constant).  Adding i_d
gives the network the information it needs to compute the correct decoupling
feedforward implicitly.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from config import PARAMS, SIM, REWARD


class TractionRectifierEnv(gym.Env):
    """
    Single-phase traction rectifier environment for TD3 training.

    The agent outputs normalised dq voltage commands and the environment
    integrates the plant ODEs using a fixed-step Euler method (dt = 0.1 ms).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, mode="train", render_mode=None):
        """
        Args:
            mode: "train" — randomises load each episode for generalisation
                  "eval"  — uses nominal load for consistent evaluation
        """
        super().__init__()
        self.mode = mode
        self.render_mode = render_mode

        # System parameters
        self.p = PARAMS
        self.dt = SIM["dt"]
        self.max_steps = SIM["episode_steps"]
        self.max_int = SIM["max_int"]   # anti-windup saturation

        # Reward weights
        self.Q1 = REWARD["Q1"]
        self.Q2 = REWARD["Q2"]
        self.Q3      = REWARD["Q3"]
        self.Q3_clip = REWARD["Q3_clip"] * PARAMS["I_max"]  # absolute A/step cap
        self.penalty = REWARD["penalty"]

        # ── Observation space: 5 normalised states ─────────────────────────
        # [V_dc_err_norm, integral_V_dc_err_norm, i_q_err_norm,
        #  integral_i_q_err_norm, i_d_norm]
        # All clipped to [-1, 1] after normalisation.
        # BUG FIX: expanded from 4→5 dims; i_d added (see module docstring).
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(5,), dtype=np.float32
        )

        # ── Action space: 2 normalised voltages ────────────────────────────
        # [u_abd_norm, u_abq_norm] ∈ [-1, 1]
        # Actual voltage = norm × V_dc/2
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Internal state (will be initialised in reset())
        self.i_d = 0.0      # d-axis current, A
        self.i_q = 0.0      # q-axis current, A
        self.v_dc = 0.0     # DC link voltage, V
        self.int_V_err = 0.0  # Integral of DC voltage error
        self.int_iq_err = 0.0  # Integral of q-axis current error
        self.prev_i_d          = 0.0    # Previous step i_d — used for ripple penalty
        self.R_load            = self.p["R_load_nom"]
        self.load_step_step       = None   # step index at which load changes (set in reset)
        self.R_load_after         = self.p["R_load_nom"]
        # BUG FIX: replaced boolean flag with a continuous probability [0, 1].
        # train.py linearly ramps this from 0.0 → 1.0 between curriculum_start
        # and curriculum_end rather than flipping it to 1.0 all at once.
        self.load_step_probability = 0.0   # ramped by train.py
        self.step_count           = 0

        # Track history for rendering
        self.history = {"v_dc": [], "i_d": [], "i_q": [], "reward": []}

    # ─── Reset ────────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Randomise load resistance for training generalisation
        if self.mode == "train":
            self.R_load = self.np_random.uniform(
                self.p["R_load_min"], self.p["R_load_max"]
            )
            # Mid-episode load step — probability ramps from 0 → 1 during curriculum.
            # BUG FIX: was a binary enabled/disabled flag (old: load_steps_enabled).
            # Now train.py linearly increases load_step_probability so the agent
            # adapts gradually rather than facing a sudden 0%→100% distribution
            # shift that caused catastrophic forgetting.
            if self.np_random.random() < self.load_step_probability:
                self.load_step_step = int(self.np_random.uniform(0.2, 0.7) * self.max_steps)
                self.R_load_after   = self.np_random.uniform(
                    self.p["R_load_min"], self.p["R_load_max"]
                )
            else:
                self.load_step_step = None
                self.R_load_after   = self.R_load
        else:
            self.R_load = self.p["R_load_nom"]
            self.load_step_step = None   # no load step during evaluation
            self.R_load_after   = self.p["R_load_nom"]

        # Initialise system states near steady-state with small noise.
        # Steady-state d-axis current (power balance):
        #   P_dc = V_dc_ref² / R_load
        #   P_ac = V_m * i_d_ss / 2  →  i_d_ss = 2*P_dc / V_m
        p = self.p
        V_dc_ref = p["V_dc_ref"]
        P_dc = V_dc_ref**2 / self.R_load
        i_d_ss = 2.0 * P_dc / p["V_m"]   # nominal steady-state i_d

        noise_scale = 0.1
        self.v_dc = V_dc_ref * (1.0 + noise_scale * self.np_random.uniform(-1, 1))
        self.i_d  = i_d_ss  * (1.0 + noise_scale * self.np_random.uniform(-1, 1))
        self.i_q  = 0.0     + noise_scale * self.np_random.uniform(-1, 1)
        self.int_V_err = 0.0
        self.int_iq_err = 0.0
        self.prev_i_d   = self.i_d   # initialise to starting i_d → zero delta on step 1
        self.step_count = 0

        # Reset history
        self.history = {"v_dc": [], "i_d": [], "i_q": [], "reward": []}

        obs = self._get_obs()
        return obs, {}

    # ─── Step ─────────────────────────────────────────────────────────────────
    def step(self, action):
        """
        Execute one control step.

        Args:
            action: np.array([u_abd_norm, u_abq_norm]) ∈ [-1, 1]

        Returns:
            obs, reward, terminated, truncated, info
        """
        # Clip action to valid range (safety)
        action = np.clip(action, -1.0, 1.0)
        u_abd_norm, u_abq_norm = action[0], action[1]

        # Mid-episode load step (training mode only)
        if self.load_step_step is not None and self.step_count == self.load_step_step:
            self.R_load = self.R_load_after

        # Snapshot i_d before the ODE step — used for the ripple penalty below
        i_d_prev = self.i_d

        # Convert normalised actions to actual converter voltages.
        # For a single-phase H-bridge, average output voltage range is [-V_dc, +V_dc].
        # The normalised action maps: u_abd = action * V_dc  (Paper 2, Eq.4-5)
        u_abd = u_abd_norm * self.v_dc
        u_abq = u_abq_norm * self.v_dc

        # ── Integrate ODEs (Euler method) ─────────────────────────────────
        p = self.p  # shorthand

        # Grid voltage in dq frame (d-aligned): u_nd = V_m, u_nq = 0
        u_nd = p["V_m"]
        u_nq = 0.0
        omega = p["omega"]

        # Eq. 1: d-axis current dynamics
        di_d = (1.0 / p["L_n"]) * (
            u_nd - p["R_n"] * self.i_d + omega * p["L_n"] * self.i_q - u_abd
        )

        # Eq. 2: q-axis current dynamics
        di_q = (1.0 / p["L_n"]) * (
            u_nq - p["R_n"] * self.i_q - omega * p["L_n"] * self.i_d - u_abq
        )

        # Average DC current (power balance)
        # Prevent division by zero if v_dc is very small
        if abs(self.v_dc) > 1.0:
            i_dc = (u_abd * self.i_d + u_abq * self.i_q) / (2.0 * self.v_dc)
            # Factor of 2 accounts for the single-phase power averaging
        else:
            i_dc = 0.0

        # Eq. 3: DC voltage dynamics
        dv_dc = (1.0 / p["C_d"]) * (i_dc - self.v_dc / self.R_load)

        # Update states (forward Euler integration)
        self.i_d  += di_d  * self.dt
        self.i_q  += di_q  * self.dt
        self.v_dc += dv_dc * self.dt

        # ── Update integral states (with anti-windup) ─────────────────────
        V_dc_err = p["V_dc_ref"] - self.v_dc
        i_q_err  = 0.0 - self.i_q  # reference is 0 (unity PF)

        self.int_V_err  += V_dc_err * self.dt
        self.int_iq_err += i_q_err  * self.dt

        # Anti-windup: saturate integral states
        self.int_V_err  = np.clip(self.int_V_err,  -self.max_int, self.max_int)
        self.int_iq_err = np.clip(self.int_iq_err, -self.max_int, self.max_int)

        # ── Compute reward ────────────────────────────────────────────────
        # Check constraint violation (d = 1 if violated).
        # Bounds are wide so violations only occur in extreme instability,
        # not during normal large-error learning transients.
        violated = (
            self.v_dc > p["V_dc_max"] or
            self.v_dc < p["V_dc_min"] or
            abs(self.i_d) > p["I_max"] or
            abs(self.i_q) > p["I_max"]
        )
        d = 1.0 if violated else 0.0

        # i_d rate-of-change (ripple) — zero when i_d is perfectly smooth.
        # Clipped before squaring so that large transients (random exploration,
        # load steps) cannot dominate Q1/Q2 and destroy the reward signal.
        delta_id = self.i_d - i_d_prev
        delta_id_clipped = np.clip(abs(delta_id), 0.0, self.Q3_clip)

        # Reward = tracking penalty + ripple penalty + constraint penalty.
        # Q1/Q2: voltage and reactive-current tracking (paper objective)
        # Q3:    penalises clipped |Δi_d|² → smooth i_d → lower AC THD
        # See config.py REWARD section for calibration notes.
        reward = (
            -(self.Q1 * V_dc_err**2 + self.Q2 * i_q_err**2)
            - self.Q3 * delta_id_clipped**2
            - self.penalty * d
        )

        # ── Store history ─────────────────────────────────────────────────
        self.history["v_dc"].append(self.v_dc)
        self.history["i_d"].append(self.i_d)
        self.history["i_q"].append(self.i_q)
        self.history["reward"].append(reward)

        # ── Done conditions ───────────────────────────────────────────────
        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        # NOTE: No early termination on voltage collapse.
        # Early termination was removed because the agent learned to
        # deliberately collapse the voltage in ~45 steps to avoid
        # accumulating 1000 steps of constraint penalties (reward hacking).
        # The agent must now survive the full episode length.
        terminated = False

        info = {
            "V_dc": self.v_dc,
            "i_d": self.i_d,
            "i_q": self.i_q,
            "V_dc_err": V_dc_err,
            "i_q_err": i_q_err,
            "R_load": self.R_load,
            "violated": violated,
        }

        obs = self._get_obs()
        return obs, reward, terminated, truncated, info

    # ─── Observation builder ──────────────────────────────────────────────────
    def _get_obs(self):
        """
        Construct and normalise the 5-element state vector.

        Returns:
            np.array([V_dc_err_norm, int_V_err_norm, i_q_err_norm,
                      int_iq_err_norm, i_d_norm])

        BUG FIX: i_d_norm added as 5th element.
        The q-axis ODE has coupling term -omega*L_n*i_d ≈ 82V at nominal load.
        Without i_d in the state the actor is blind to this coupling and cannot
        set u_abq correctly when i_d changes during load transients.
        """
        p = self.p

        V_dc_err = p["V_dc_ref"] - self.v_dc
        i_q_err  = 0.0 - self.i_q

        # Normalise to [-1, 1] using pre-defined bounds
        V_dc_err_norm   = V_dc_err        / p["V_err_bound"]
        int_V_err_norm  = self.int_V_err  / p["V_err_int_bound"]
        i_q_err_norm    = i_q_err         / p["I_q_bound"]
        int_iq_err_norm = self.int_iq_err / p["I_q_int_bound"]
        # i_d normalised by I_d_bound (nominal ≈52A; transient peaks ≈120A)
        i_d_norm        = self.i_d        / p["I_d_bound"]

        obs = np.array([
            V_dc_err_norm,
            int_V_err_norm,
            i_q_err_norm,
            int_iq_err_norm,
            i_d_norm,
        ], dtype=np.float32)

        # Clip to [-1, 1] in case of extreme transients
        return np.clip(obs, -1.0, 1.0)

    # ─── Simulate load step (for evaluation) ──────────────────────────────────
    def simulate_load_step(self, agent, initial_load, final_load, step_time_ms,
                            total_time_ms=200):
        """
        Simulate a load step change event.
        Used in evaluate.py to test transient response.

        Args:
            agent:          Trained TD3 agent (must have .select_action(obs) method)
            initial_load:   Load resistance before step, Ohm
            final_load:     Load resistance after step, Ohm
            step_time_ms:   Time of load step, ms
            total_time_ms:  Total simulation time, ms

        Returns:
            time_arr, v_dc_arr, i_d_arr, i_q_arr
        """
        obs, _ = self.reset()
        self.R_load = initial_load  # Override reset load

        n_steps = int(total_time_ms * 1e-3 / self.dt)
        step_idx = int(step_time_ms * 1e-3 / self.dt)

        time_arr  = np.zeros(n_steps)
        v_dc_arr  = np.zeros(n_steps)
        i_d_arr   = np.zeros(n_steps)
        i_q_arr   = np.zeros(n_steps)

        for k in range(n_steps):
            time_arr[k] = k * self.dt * 1e3   # ms
            v_dc_arr[k] = self.v_dc
            i_d_arr[k]  = self.i_d
            i_q_arr[k]  = self.i_q

            if k == step_idx:
                self.R_load = final_load   # Apply load step

            action = agent.select_action(obs, noise=False)
            obs, _, term, trunc, _ = self.step(action)
            if term or trunc:
                break

        return time_arr[:k+1], v_dc_arr[:k+1], i_d_arr[:k+1], i_q_arr[:k+1]

    # ─── Render ───────────────────────────────────────────────────────────────
    def render(self):
        if self.render_mode == "human":
            print(f"Step {self.step_count:4d} | "
                  f"V_dc={self.v_dc:7.2f}V | "
                  f"i_d={self.i_d:7.3f}A | "
                  f"i_q={self.i_q:7.3f}A | "
                  f"R_load={self.R_load:.1f}Ω")
