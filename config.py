"""
config.py — Central configuration for all system parameters.

Two modes are available:
  - 'test': Scaled-down 220V / 400V system (good for rapid training and verification)
  - 'crh5': Full-scale CRH5 traction rectifier (3600V DC, real train parameters)

CRH5 parameter source (SOLID, peer-reviewed):
  Liu Z., Yan Q., Tasiu I.A., Zhang Y., Hu K., Dragičević T.,
  "A Model Predictive Control Considering Parameters and System Uncertainties
  for Suppressing Low-Frequency Oscillations of Traction Dual Rectifiers,"
  IEEE Trans. Transport. Electrif., vol. 7, no. 3, pp. 1031-1041, Sep. 2021.
  DOI: 10.1109/TTE.2020.3038820
  Parameters taken from Table I of the above paper.
  Authors are from Southwest Jiaotong University (SWJTU) — the primary
  institution for CRH traction drive research in China.

V_m update (2026-05-04):
  Supervisor confirmed secondary winding is 1550V RMS, not 1800V RMS.
  Peak voltage: 1550 × sqrt(2) = 2192.0V.
"""

import numpy as np

# ─── Choose your mode ────────────────────────────────────────────────────────
MODE = "crh5"   # "test" = 220V/400V scaled system | "crh5" = full-scale 1550V RMS/3600V


# ─── System Parameters ────────────────────────────────────────────────────────
if MODE == "test":
    # Scaled 220V AC / 400V DC test system (easy to train on)
    PARAMS = {
        "V_m":          311.0,      # Grid voltage amplitude (peak), V  [220V RMS]
        "omega":        314.159,    # Grid angular frequency, rad/s  [50 Hz]
        "L_n":          5e-3,       # Transformer + line inductance, H
        "R_n":          0.1,        # Series resistance, Ohm
        "C_d":          2e-3,       # DC link capacitance, F
        "V_dc_ref":     400.0,      # DC voltage reference, V
        "R_load_nom":   20.0,       # Nominal load resistance, Ohm
        "R_load_min":   10.0,       # Minimum load (heavy load), Ohm
        "R_load_max":   50.0,       # Maximum load (light load), Ohm
        "V_dc_max":     700.0,      # Max allowed DC voltage, V
        "V_dc_min":     100.0,      # Min allowed DC voltage, V
        "I_max":        200.0,      # Max allowed AC current magnitude, A
        "V_err_bound":  200.0,      # V_dc error normalisation bound, V
        "I_q_bound":    300.0,      # i_q error normalisation bound, A
        "V_err_int_bound": 20.0,    # Integral of V error normalisation bound, V·s
        "I_q_int_bound":   30.0,    # Integral of i_q error normalisation bound, A·s
        "I_d_bound":    150.0,      # i_d normalisation bound, A
    }

elif MODE == "crh5":
    # CRH5 single-phase traction rectifier — SOLID parameters from peer-reviewed paper
    #
    # SOURCE: Liu et al., IEEE Trans. Transport. Electrif., vol. 7, no. 3, 2021, Table I.
    # Southwest Jiaotong University / DTU — CRH5 EMU dual rectifier system.
    #
    # CALIBRATION NOTES (updated 2026-05-04 — supervisor confirmed V_m)
    # ─────────────────────────────────────────────────────────────────────────────────
    # Paper params:  R_n=0.145Ω, L_n=5.4mH, C_d=9mF, R_load=25Ω, V_dc_ref=3600V
    # V_m: supervisor confirmed 1550V RMS secondary → peak = 1550×√2 = 2192V
    # Load step: Liu et al. Fig.12 shows R_load step from 25Ω → 12.5Ω (heavy load)
    #
    # Key physics (V_m=2192V, R_load_min=12.5Ω per paper):
    #   Nominal i_d_ss = 2×(3600²/25)/2192   = 472.8A
    #   Heavy  i_d_ss  (R=12.5Ω, paper load) = 2×(3600²/12.5)/2192 = 945.6A
    #   Light  i_d_ss  (R=60Ω)               = 196.7A
    #   Cross-coupling ω·L_n·i_d at nominal = 314×5.4e-3×473 = 802V
    #   Current time constant τ = L/R = 5.4e-3/0.145  = 37.2ms
    #   DC voltage time constant τ = R·C = 25×9e-3     = 225ms
    #
    # Normalisation bound derivations:
    #   V_err_bound     600V  — ±10% init noise on 3600V = ±360V; 600V = 1.67× headroom
    #   V_err_int_bound  50V·s — 360V × 0.1s = 36 V·s; 50 = safe headroom
    #   I_q_bound       500A  — heavy-load peak transient; 500A = safe margin
    #   I_q_int_bound    80A·s — wider bound to avoid observation saturation
    #   I_d_bound      1200A  — 945.6A heavy-load SS + 27% headroom ✓
    #   I_max          2000A  — hard safety limit: 2.1× heavy-load steady state
    PARAMS = {
        "V_m":          2192.0,     # Peak of 1550V RMS secondary voltage, V
        "omega":        314.159,    # Grid angular frequency, rad/s  [50 Hz]
        # ── Liu et al. 2021, Table I ───────────────────────────────────────
        "L_n":          5.4e-3,     # Traction line-side inductance, H
        "R_n":          0.145,      # Traction line-side resistance, Ohm
        "C_d":          9e-3,       # DC-side capacitance, F
        "V_dc_ref":     3600.0,     # DC voltage reference, V
        "R_load_nom":   25.0,       # Nominal equivalent load, Ohm
        "R_load_min":   20.0,       # Heavy load, Ohm 
        "R_load_max":   60.0,       # Light load, Ohm  (updated from 50 — wider range)
        # ───────────────────────────────────────────────────────────────────
        "V_dc_max":     6000.0,     # Max allowed DC voltage — wide for learning, V
        "V_dc_min":      800.0,     # Min allowed DC voltage — wide for learning, V
        "I_max":        2000.0,     # Max allowed AC current, A  (updated from 1500)
        "V_err_bound":   600.0,     # V_dc error normalisation bound, V
        "I_q_bound":     500.0,     # i_q error normalisation bound, A  (updated from 300)
        "V_err_int_bound": 50.0,    # Integral of V error normalisation bound, V·s
        "I_q_int_bound":   80.0,    # Integral of i_q error normalisation bound, A·s
                                    # (updated from 30 — wider to prevent saturation)
        "I_d_bound":    1200.0,     # i_d normalisation bound, A  (updated from 1100)
    }


# ─── Simulation Parameters ────────────────────────────────────────────────────
SIM = {
    "dt":            1e-4,      # Control time step, s  (0.1 ms → 10 kHz control rate)
    "episode_steps": 1000,      # Steps per episode  (1000 × 0.1ms = 100ms = 5 AC cycles)
    "max_int":       100.0,     # Integral state saturation limit (anti-windup)
}

# ─── TD3 Hyperparameters ──────────────────────────────────────────────────────
TD3 = {
    "gamma":            0.99,       # Discount factor
    "tau":              0.005,      # Soft update coefficient (Polyak averaging)
    "lr_actor":         3e-4,       # Actor learning rate
    "lr_critic":        3e-4,       # Critic learning rate
    "batch_size":       256,        # Mini-batch size
    "buffer_size":      int(1e6),   # Replay buffer capacity
    "hidden_dim":       256,        # Neurons per hidden layer
    "policy_noise":     0.2,        # Std of target policy smoothing noise
    "noise_clip":       0.5,        # Clip range for target policy noise
    "policy_delay":     2,          # Actor updated every N critic updates
    # Exploration noise schedule (linear decay):
    #   Starts at explore_noise, decays to explore_noise_final by
    #   noise_decay_end_step, then held flat at the floor.
    #   Wide start (0.1) encourages diverse early exploration;
    #   low floor (0.02) prevents late-training oscillation.
    #   Decay end at 375k (midpoint of 750k total) — exploitation phase from there.
    "explore_noise":        0.1,        # Initial exploration noise std
    "explore_noise_final":  0.02,       # Final exploration noise floor
    "noise_decay_end_step": 375_000,    # Step at which noise reaches floor; flat 0.02 after
    # LR DECAY REMOVED (2026-05-07):
    # One-shot halving was unreliable — it helped in run 1 (coincided with instability)
    # but in run 2 it fired at step 375k right when the agent hit its best-ever policy
    # (V_err=29.80V, reward=-14.63 at step 365k) and immediately crashed reward to -314.88.
    # Recovery took 45k steps and the peak was never regained. A constant LR of 3e-4
    # found that policy without any LR reduction, so no reduction is needed.
    # train.py handles the absence of these keys gracefully (returns None → skips decay).
    # Fujimoto et al. 2018 (official TD3 repo) default: start_timesteps=25000.
    # 25 episodes of random exploration (vs 5) fills the replay buffer with
    # diverse state coverage before critic training begins → better early Q-estimates.
    "start_steps":      25000,      # Random exploration steps before policy training
    "update_after":     25000,      # Start training after warm-up completes
    "update_every":     1,          # Train every N env steps
}

# ─── Reward Function Weights ──────────────────────────────────────────────────
# Calibration goal: episode rewards in range [-500, 0] for stable TD3.
#
# CRH5 MODE with supervisor-confirmed V_m=2192V, R=25Ω:
#   Nominal i_d_ss = 472.8A.  Typical V_err=360V at 10% init deviation.
#   Q1=2e-6: 2e-6×360² = 0.26/step → 259/episode ✓ (well-scaled)
#   Q2=2e-6: 2e-6×50²  = 0.005/step → 5/episode  ✓ (balanced with Q1)
#
# NOTE: Q2 was tested at 2e-5 — it caused the policy to sacrifice voltage
# regulation for reactive-current tracking. V_err regressed from ~30V to
# ~117V. Q2 rolled back to 2e-6 = Q1 (equal weighting, documented here).
#
# Q3 CALIBRATION NOTE (updated — reward hacking fix):
#   Q3=5e-4 at clip=10A: 5e-4×10²=0.05/step → 50/episode.
#   This was ~19% of the Q1 tracking budget (259/episode), large enough for
#   TD3 to learn smooth actions (minimise Q3) while tolerating 91.9V voltage
#   error instead of the PI's 56.2V.  Seed-0 evaluation showed TD3 "won" on
#   reward (-10.6 vs -71.15) purely by exploiting Q3, not by better tracking.
#   Fix: Q3 reduced 10× to 5e-5 → contribution is 5/episode ≈ 2% of Q1.
#   THD is still incentivised but can no longer dominate voltage regulation.
#
# Constraint penalty (1.0): at most -1000 per episode (all steps violated).
if MODE == "test":
    _Q1 = 2e-5
    _Q2 = 2e-5
elif MODE == "crh5":
    _Q1 = 2e-6    # DC voltage tracking — scaled for 3600V reference
    _Q2 = 2e-6    # Q-axis current tracking — equal weight to Q1
                  # (Q2=2e-5 caused voltage regression, reverted 2026-04-22)

REWARD = {
    "Q1":   _Q1,    # Penalty weight for DC voltage error²
    "Q2":   _Q2,    # Penalty weight for q-axis current error²
    # Q3 penalises the per-step change in i_d (ripple proxy → THD).
    # Reduced 10× from 5e-4 to 5e-5 to prevent reward hacking:
    # at 5e-4 the smoothness bonus dominated tracking in seed-0, causing
    # TD3 to learn conservative smooth actions at the cost of regulation.
    # At 5e-5, Q3 contributes ~5/episode vs Q1's ~259/episode (2% budget).
    "Q3":      5e-5,  # Penalty weight for Δi_d²  (was 5e-4 — caused reward hacking)
    "Q3_clip": 0.005, # Fraction of I_max → 10A clip threshold (crh5)
    "penalty": 1.0,   # Hard penalty for constraint violation
}

# ─── PI Baseline Controller Parameters ───────────────────────────────────────
# CRH5 gains derived analytically for Liu et al. 2021 params: L=5.4mH, R=0.145Ω,
# C_d=9mF, R_load=25Ω, and supervisor-confirmed V_m=2192V (1550V RMS).
#
# Inner current loop (pole-zero cancellation):
#   Plant pole: s = -R/L = -0.145/0.00540 = -26.85 rad/s
#   PI zero cancels plant pole: Ki/Kp = R/L → Ki_id = 2.0 × 26.85 ≈ 53.7 → 50 ✓
#   Closed-loop bandwidth: ωci = Kp_id/L = 2.0/0.0054 = 370 rad/s (59 Hz) ✓
#
# Outer voltage loop (symmetrical optimum with inner-loop delay approximation):
#   Inner loop bandwidth as equivalent delay: σ ≈ 1/ωci ≈ 2.7ms
#   Optimal integral time: Ti_v ≈ 4×σ ≈ 10.8ms → Ki_v = Kp_v/Ti_v = 1.0/0.0108 ≈ 92.6
#   Crossover frequency: ωco ≈ Kp_v × R_load / τ_v = 1.0×25/0.225 = 111 rad/s
#   Phase margin at ωco: PM ≈ 90° - atan(Ki_v/Kp_v/ωco) - atan(τ_v×ωco) ≈ 54° ✓
#   Loop separation: ωci/ωco = 370/111 ≈ 3.3× (inner >> outer, cascade stable) ✓
#
#   NOTE: Ki_v=5 gives PM≈89° (over-damped, very slow disturbance rejection).
#   A weak PI would inflate TD3's apparent advantage in publication comparisons.
#   Ki_v=100 is the nearest standard value to the analytical optimum (≈93).
PI = {
    "Kp_v":  1.0,    # Outer voltage loop proportional gain
    "Ki_v":  100.0,  # Outer voltage loop integral gain (analytical optimum ≈93, rounded to 100)
    "Kp_id": 2.0,    # Inner d-axis current loop Kp  (updated from 1.5)
    "Ki_id": 50.0,   # Inner d-axis current loop Ki
    "Kp_iq": 2.0,    # Inner q-axis current loop Kp
    "Ki_iq": 50.0,   # Inner q-axis current loop Ki
    "i_d_max":  1000.0 if MODE == "crh5" else 100.0,  # Max d-axis current ref, A
    "v_ab_max": None,   # Not used (env clips to ±1)
}

# ─── Training Loop Parameters ─────────────────────────────────────────────────
TRAIN = {
    "total_steps":          750_000,    # Total env interaction steps
                                        # Extended from 500k: with curriculum ending at 200k,
                                        # only 300k post-curriculum steps remain at 500k total.
                                        # Seed-0 showed late degradation at 420k–500k from which
                                        # the agent never recovered.  750k gives 550k post-
                                        # curriculum steps and room to survive mid-training
                                        # oscillations and converge properly.
    "eval_interval":          5_000,    # Evaluate every N steps
    "eval_episodes":              5,    # Episodes per evaluation
    "save_interval":         10_000,    # Save model every N steps (was 20k — more checkpoints)
    "seed":                      0,
    "model_dir":       "results/models",
    "log_dir":         "results/logs",
    "plot_dir":        "results/plots",
    # Curriculum: load-step probability ramps from 0 to load_step_prob_max
    # between curriculum_start and curriculum_end.
    #
    # Capped at 0.85 (not 1.0) to retain 15% disturbance-free episodes throughout
    # training — prevents catastrophic forgetting of stable regulation.
    #
    # TIMING UPDATE (seed-0 post-mortem):
    #   Previous 50k→120k was too aggressive — training curves showed two
    #   catastrophic collapses (at ~150k and ~350k steps) where reward crashed
    #   from near-0 back to -2500.  The policy had not stabilised voltage
    #   tracking before load steps began destabilising it.
    #   Fix: start pushed to 100k, end to 200k.  Agent now has 100k steps of
    #   pure voltage-tracking before any load disturbance, and a 100k-step
    #   gradual ramp (vs 70k) to build robustness without collapse.
    "load_step_curriculum_start": 100_000,  # Step at which load-step prob begins rising
    "load_step_curriculum_end":   200_000,  # Step at which load-step prob reaches max
    "load_step_prob_max":           0.85,   # Max load-step episode probability
}

# ─── Publication-Grade Evaluation Parameters ──────────────────────────────────
# Common Random Numbers (CRN) protocol for paired TD3 vs PI comparison.
# Both controllers run on the SAME seed-determined initial conditions and
# disturbance sequences, so the within-pair difference TD3−PI has lower
# variance → statistically valid conclusion with fewer samples.
#
# 10 seeds × 10 episodes = 100 paired comparisons per metric.
# Report: mean ± SEM of the paired differences (diff_v_err_mean ± diff_v_err_sem).
EVAL = {
    "seed_list":     [0, 7, 11, 17, 23, 42, 72, 99, 123, 256],
    "n_episodes":    10,
    "log_waveforms": True,
    "report_dir":    "results/evaluation",
}
