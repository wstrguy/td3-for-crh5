"""
evaluate.py — Comparison evaluation: TD3 agent vs. PI baseline controller.

Run after training:
    python evaluate.py                          # default model dir from config
    python evaluate.py --model-dir results/models_seed42 --run-tag seed42

What this script produces:
  results/plots/
    steady_state_comparison.png  — DC voltage + current responses
    load_step_response.png       — Transient response to sudden load step
    robustness_sweep.png         — Performance vs. load (generalisation)
    thd_analysis.png             — AC current waveform + harmonic spectrum
    comparison_table.csv         — ALL metrics for thesis/paper table

  results/evaluation/
    paired_eval_per_seed.csv     — Per-seed TD3 vs PI paired metrics
    paired_eval_aggregate.csv    — Mean ± SEM across all seeds (paper numbers)
    waveforms_seed*.npz          — Raw waveforms for offline analysis

STATISTICAL METHODOLOGY
────────────────────────
Paired Monte Carlo with Common Random Numbers (CRN):
  Both TD3 and PI run on the same seed-determined initial conditions
  and disturbance sequences. The within-pair difference TD3−PI has
  lower variance than either controller's standalone mean, so fewer
  samples are needed for statistical significance.
  Report: mean ± SEM of diff_v_err across 10 seeds × 10 episodes = 100
  paired comparisons.

THD COMPLIANCE
──────────────
IEEE Std. 519-2014:  THD_I < 5%  at the Point of Common Coupling
Chinese GB/T 14549:  Similar limits for railway traction systems
"""

import argparse
import os
import sys
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from env import TractionRectifierEnv
from agent import TD3Agent
from controllers import CascadePIController, SafetyLayer
from config import PARAMS, SIM, TRAIN
# Import EVAL config (falls back to sensible defaults if not present)
try:
    from config import EVAL
except ImportError:
    EVAL = {
        "seed_list":     [0, 7, 11, 17, 23, 42, 72, 99, 123, 256],
        "n_episodes":    10,
        "log_waveforms": True,
        "report_dir":    "results/evaluation",
    }
from utils import (compute_thd_from_episode, plot_thd_analysis, thd_summary_table)


# ── Helper: deterministic seeding for paired evaluation ───────────────────────
def _seed_all(seed: int):
    """Seed every RNG that could inject non-determinism into the eval loop."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False


# ── Helper: run one episode with either agent ──────────────────────────────────
def run_episode(controller, env, use_pi=False, safety: SafetyLayer = None,
                seed: int = None):
    """
    Run a complete episode with the given controller.

    Args:
        controller: TD3Agent or CascadePIController
        env:        TractionRectifierEnv instance
        use_pi:     If True, feed physical states directly to PI controller
        safety:     Optional SafetyLayer — applied to TD3 actions only
        seed:       Seed threaded to env.reset() for paired CRN evaluation.
                    Both TD3 and PI use the same seed -> same initial conditions.

    Returns:
        time_arr (ms), v_dc_arr, i_d_arr, i_q_arr, total_reward
    """
    if seed is not None:
        obs, _ = env.reset(seed=seed)
    else:
        obs, _ = env.reset()
    dt_ms = SIM["dt"] * 1e3   # convert to ms

    times   = []
    v_dc    = []
    i_d_arr = []
    i_q_arr = []
    total_reward = 0.0
    step = 0

    done = False
    while not done:
        times.append(step * dt_ms)

        if use_pi:
            action = controller.select_action(
                i_d=env.i_d, i_q=env.i_q, v_dc=env.v_dc
            )
        else:
            action = controller.select_action(obs, noise=False)
            if safety is not None:
                action, _ = safety.filter(action, env.v_dc, env.i_d, env.i_q)

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        step += 1

        v_dc.append(info["V_dc"])
        i_d_arr.append(info["i_d"])
        i_q_arr.append(info["i_q"])

    return (np.array(times), np.array(v_dc),
            np.array(i_d_arr), np.array(i_q_arr), total_reward)


# ── Helper: run longer episode (for reliable THD) ─────────────────────────────
def run_long_episode(controller, env, n_ac_cycles: int = 20, use_pi: bool = False,
                     settle_cycles: int = 5, safety: SafetyLayer = None,
                     seed: int = None):
    """
    Run for settle_cycles (discarded) then n_ac_cycles (kept for THD).

    The settling period removes the startup transient so THD is measured
    on true steady-state waveforms only.

    Returns:
        i_d_arr, i_q_arr -- numpy arrays, length = n_ac_cycles * steps_per_cycle
    """
    dt   = SIM["dt"]
    f0   = 50.0
    n_settle  = int(settle_cycles * (1.0 / f0) / dt)
    n_collect = int(n_ac_cycles   * (1.0 / f0) / dt)

    if seed is not None:
        obs, _ = env.reset(seed=seed)
    else:
        obs, _ = env.reset()
    if use_pi:
        controller.reset()

    i_d_arr = np.zeros(n_collect)
    i_q_arr = np.zeros(n_collect)

    settle_step = 0
    collect_k   = 0
    in_settle   = True
    max_iter    = (n_settle + n_collect) * 10

    for _ in range(max_iter):
        if collect_k >= n_collect:
            break

        if not in_settle:
            i_d_arr[collect_k] = env.i_d
            i_q_arr[collect_k] = env.i_q
            collect_k += 1

        if use_pi:
            action = controller.select_action(i_d=env.i_d, i_q=env.i_q, v_dc=env.v_dc)
        else:
            action = controller.select_action(obs, noise=False)
            if safety is not None:
                action, _ = safety.filter(action, env.v_dc, env.i_d, env.i_q)

        obs, _, term, trunc, _ = env.step(action)

        if in_settle:
            settle_step += 1
            if settle_step >= n_settle:
                in_settle = False

        # Crash recovery: restart settling so THD data stays clean
        if term:
            obs, _ = env.reset()
            if use_pi:
                controller.reset()
            in_settle   = True
            settle_step = 0

    return i_d_arr[:collect_k], i_q_arr[:collect_k]


# ── Helper: simulate load step ────────────────────────────────────────────────
def simulate_load_step(controller, env, R_initial, R_final,
                        step_ms=50, total_ms=200, use_pi=False,
                        safety: SafetyLayer = None, seed: int = None):
    """Simulate a sudden load resistance step change."""
    if seed is not None:
        obs, _ = env.reset(seed=seed)
    else:
        obs, _ = env.reset()
    env.R_load = R_initial

    n_steps  = int(total_ms * 1e-3 / SIM["dt"])
    step_idx = int(step_ms  * 1e-3 / SIM["dt"])
    dt_ms    = SIM["dt"] * 1e3

    times   = np.zeros(n_steps)
    v_dc    = np.zeros(n_steps)
    i_q_arr = np.zeros(n_steps)

    if use_pi:
        controller.reset()

    for k in range(n_steps):
        times[k]   = k * dt_ms
        v_dc[k]    = env.v_dc
        i_q_arr[k] = env.i_q

        if k == step_idx:
            env.R_load = R_final

        if use_pi:
            action = controller.select_action(i_d=env.i_d, i_q=env.i_q, v_dc=env.v_dc)
        else:
            action = controller.select_action(obs, noise=False)
            if safety is not None:
                action, _ = safety.filter(action, env.v_dc, env.i_d, env.i_q)

        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            n_steps = k + 1
            break

    return times[:n_steps], v_dc[:n_steps], i_q_arr[:n_steps]


# ── Paired Monte Carlo evaluation (Common Random Numbers) ─────────────────────
def paired_monte_carlo_evaluation(td3, pi_ctrl, safety, seed_list, n_episodes_per_seed,
                                    report_dir, log_waveforms=True):
    """
    Publication-grade paired evaluation using Common Random Numbers (CRN).

    For each seed in seed_list, both TD3 and PI run in fresh environments
    seeded with the SAME seed. The within-pair difference TD3-PI has lower
    variance than either controller's standalone mean, so fewer samples
    are needed to establish statistical significance.

    Saves raw (V_dc, i_d, i_q) trajectories as .npz for offline analysis
    (quantile plots, failure-mode inspection, reviewer raw-data requests).

    Returns:
        dict with 'summary_df' (pandas DataFrame), 'aggregate' (dict)
    """
    os.makedirs(report_dir, exist_ok=True)
    p   = PARAMS
    ref = p["V_dc_ref"]
    results = []

    print(f"\n[Paired-Eval] CRN evaluation: "
          f"{len(seed_list)} seeds x {n_episodes_per_seed} episodes x 2 controllers "
          f"= {len(seed_list)*n_episodes_per_seed*2} total runs...")

    for seed in seed_list:
        env_td3 = TractionRectifierEnv(mode="eval")
        env_pi  = TractionRectifierEnv(mode="eval")
        pi_ctrl.reset()

        td3_rewards, td3_v_errs, td3_iq_errs = [], [], []
        pi_rewards,  pi_v_errs,  pi_iq_errs  = [], [], []

        waveforms = {"td3": [], "pi": []}

        for ep in range(n_episodes_per_seed):
            # Per-episode seed offsets: reproducible but distinct initial conditions.
            # Same offset for both controllers -> they are paired (CRN).
            ep_seed = seed * 10_000 + ep

            safety.reset_stats()
            t_td3, v_td3, id_td3, iq_td3, r_td3 = run_episode(
                td3, env_td3, use_pi=False, safety=safety, seed=ep_seed)
            pi_ctrl.reset()
            t_pi,  v_pi,  id_pi,  iq_pi,  r_pi  = run_episode(
                pi_ctrl, env_pi, use_pi=True, seed=ep_seed)

            td3_rewards.append(r_td3)
            td3_v_errs.append(np.mean(np.abs(v_td3 - ref)))
            td3_iq_errs.append(np.mean(np.abs(iq_td3)))

            pi_rewards.append(r_pi)
            pi_v_errs.append(np.mean(np.abs(v_pi - ref)))
            pi_iq_errs.append(np.mean(np.abs(iq_pi)))

            if log_waveforms and ep == 0:
                waveforms["td3"] = {"t": t_td3, "v_dc": v_td3, "i_d": id_td3, "i_q": iq_td3}
                waveforms["pi"]  = {"t": t_pi,  "v_dc": v_pi,  "i_d": id_pi,  "i_q": iq_pi}

        # Save raw waveforms for the first episode of each seed
        if log_waveforms and waveforms["td3"]:
            np.savez_compressed(
                f"{report_dir}/waveforms_seed{seed}.npz",
                t_td3=waveforms["td3"]["t"], v_td3=waveforms["td3"]["v_dc"],
                id_td3=waveforms["td3"]["i_d"], iq_td3=waveforms["td3"]["i_q"],
                t_pi=waveforms["pi"]["t"],   v_pi=waveforms["pi"]["v_dc"],
                id_pi=waveforms["pi"]["i_d"], iq_pi=waveforms["pi"]["i_q"],
                V_dc_ref=ref, seed=seed,
            )

        row = {
            "seed":            seed,
            "td3_reward_mean": float(np.mean(td3_rewards)),
            "td3_reward_std":  float(np.std(td3_rewards)),
            "td3_v_err_mean":  float(np.mean(td3_v_errs)),
            "td3_iq_err_mean": float(np.mean(td3_iq_errs)),
            "pi_reward_mean":  float(np.mean(pi_rewards)),
            "pi_reward_std":   float(np.std(pi_rewards)),
            "pi_v_err_mean":   float(np.mean(pi_v_errs)),
            "pi_iq_err_mean":  float(np.mean(pi_iq_errs)),
            # Paired difference: negative = TD3 has LOWER error than PI
            "diff_v_err":      float(np.mean(td3_v_errs) - np.mean(pi_v_errs)),
            "diff_iq_err":     float(np.mean(td3_iq_errs) - np.mean(pi_iq_errs)),
        }
        results.append(row)
        print(f"  Seed {seed:>4d}: "
              f"TD3 V_err={row['td3_v_err_mean']:.3f}V  "
              f"PI V_err={row['pi_v_err_mean']:.3f}V  "
              f"delta={row['diff_v_err']:+.3f}V")

    df = pd.DataFrame(results)

    # Aggregate statistics (the numbers that go in the paper)
    n = len(seed_list)
    agg = {
        "n_seeds":          n,
        "n_episodes_total": n * n_episodes_per_seed,
        "td3_v_err_mean":   float(df["td3_v_err_mean"].mean()),
        "td3_v_err_sem":    float(df["td3_v_err_mean"].std(ddof=1) / np.sqrt(n)),
        "pi_v_err_mean":    float(df["pi_v_err_mean"].mean()),
        "pi_v_err_sem":     float(df["pi_v_err_mean"].std(ddof=1) / np.sqrt(n)),
        # Paired-difference SEM is the key number for statistical significance
        "diff_v_err_mean":  float(df["diff_v_err"].mean()),
        "diff_v_err_sem":   float(df["diff_v_err"].std(ddof=1) / np.sqrt(n)),
        "td3_iq_err_mean":  float(df["td3_iq_err_mean"].mean()),
        "pi_iq_err_mean":   float(df["pi_iq_err_mean"].mean()),
        "diff_iq_err_mean": float(df["diff_iq_err"].mean()),
    }

    df.to_csv(f"{report_dir}/paired_eval_per_seed.csv", index=False)
    pd.DataFrame([agg]).to_csv(f"{report_dir}/paired_eval_aggregate.csv", index=False)

    print("\n[Paired-Eval] ─────────────────────────────────────────────")
    print(f"  TD3  V_err = {agg['td3_v_err_mean']:.3f} +/- {agg['td3_v_err_sem']:.3f} V (SEM)")
    print(f"  PI   V_err = {agg['pi_v_err_mean']:.3f} +/- {agg['pi_v_err_sem']:.3f} V (SEM)")
    print(f"  delta V_err = {agg['diff_v_err_mean']:+.3f} +/- {agg['diff_v_err_sem']:.3f} V (paired SEM)")
    print(f"  [negative delta = TD3 outperforms PI]")
    print(f"[Paired-Eval] Per-seed  -> {report_dir}/paired_eval_per_seed.csv")
    print(f"[Paired-Eval] Aggregate -> {report_dir}/paired_eval_aggregate.csv")
    if log_waveforms:
        print(f"[Paired-Eval] Waveforms -> {report_dir}/waveforms_seed*.npz")

    return {"summary_df": df, "aggregate": agg, "per_seed": results}


# ── CLI argument parser ────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="TD3 vs PI evaluation -- supports per-seed model directories.")
    p.add_argument("--model-dir", type=str, default=None,
                   help="Directory containing best/ subfolder. "
                        "Default: config.TRAIN['model_dir'].")
    p.add_argument("--plot-dir", type=str, default=None,
                   help="Where to save comparison plots. "
                        "Default: config.TRAIN['plot_dir'].")
    p.add_argument("--report-dir", type=str, default=None,
                   help="Where to save paired-MC CSVs. "
                        "Default: config.EVAL['report_dir'].")
    p.add_argument("--run-tag", type=str, default=None,
                   help="Tag appended to plot/report dirs (e.g. 'seed0').")
    return p.parse_args()


# ── Main evaluation ────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Resolve output paths: CLI > run-tag-derived > config default
    model_dir  = args.model_dir or TRAIN["model_dir"]
    if args.run_tag is not None:
        default_plot   = f"{TRAIN['plot_dir']}_{args.run_tag}"
        default_report = f"{EVAL['report_dir']}_{args.run_tag}"
    else:
        default_plot   = TRAIN["plot_dir"]
        default_report = EVAL["report_dir"]
    plot_dir   = args.plot_dir   or default_plot
    report_dir = args.report_dir or default_report
    os.makedirs(plot_dir,   exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    # Seed the evaluator with the first eval seed for reproducible demo plots
    demo_seed = EVAL["seed_list"][0]
    _seed_all(demo_seed)

    print("=" * 60)
    print("  TD3 vs PI Baseline -- Performance Comparison")
    print("=" * 60)
    print(f"[Eval] Model dir:         {model_dir}")
    print(f"[Eval] Demonstrator seed: {demo_seed}")
    print(f"[Eval] Paired MC seeds:   {EVAL['seed_list']}")

    # ── Load trained TD3 agent ─────────────────────────────────────────────
    _tmp_env   = TractionRectifierEnv(mode="eval")
    state_dim  = _tmp_env.observation_space.shape[0]   # 5
    action_dim = _tmp_env.action_space.shape[0]         # 2
    td3 = TD3Agent(state_dim=state_dim, action_dim=action_dim)
    best_model_path = f"{model_dir}/best"
    if os.path.exists(best_model_path):
        td3.load(best_model_path)
        print(f"[Eval] Loaded TD3 model from {best_model_path}/")
    else:
        if args.model_dir is not None:
            raise SystemExit(
                f"[Eval] ERROR: --model-dir={args.model_dir} has no best/ subfolder.\n"
                f"       Train first:  python train.py --seed N --run-tag seedN")
        print(f"[Eval] WARNING: No trained model at {best_model_path}/ -- "
              f"running with untrained agent!")

    # ── Create PI baseline ─────────────────────────────────────────────────
    pi = CascadePIController()

    # ── Create evaluation environments ─────────────────────────────────────
    env_td3 = TractionRectifierEnv(mode="eval")
    env_pi  = TractionRectifierEnv(mode="eval")

    p   = PARAMS
    ref = p["V_dc_ref"]

    # ── Safety layer (applied to TD3 only) ────────────────────────────────
    safety = SafetyLayer()
    print(f"[Eval] Safety layer: I_soft={SafetyLayer.SOFT_I_THRESHOLD*100:.0f}% "
          f"I_hard={SafetyLayer.HARD_I_THRESHOLD*100:.0f}% of I_max={p['I_max']}A")

    # =========================================================================
    # PLOT 1: Steady-State Comparison
    # =========================================================================
    print("\n[Eval] Running steady-state comparison...")

    safety.reset_stats()
    t_td3, v_td3, id_td3, iq_td3, r_td3 = run_episode(
        td3, env_td3, use_pi=False, safety=safety, seed=demo_seed)
    print(f"  {safety.summary()}")
    pi.reset()
    t_pi,  v_pi,  id_pi,  iq_pi,  r_pi  = run_episode(
        pi,  env_pi,  use_pi=True, seed=demo_seed)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Steady-State Performance: TD3 vs PI Controller\n"
                 f"(Nominal load: {p['R_load_nom']}ohm, V_dc_ref = {ref}V)", fontsize=12)

    ax = axes[0, 0]
    ax.plot(t_td3, v_td3, "b-",  label="TD3", linewidth=1.5)
    ax.plot(t_pi,  v_pi,  "r--", label="PI",  linewidth=1.5)
    ax.axhline(ref, color="k", linestyle=":", linewidth=1, label=f"Reference ({ref}V)")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("DC Voltage (V)")
    ax.set_title("DC Link Voltage"); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t_td3, v_td3 - ref, "b-",  label="TD3", linewidth=1.5)
    ax.plot(t_pi,  v_pi  - ref, "r--", label="PI",  linewidth=1.5)
    ax.axhline(0, color="k", linestyle=":", linewidth=1)
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Voltage Error (V)")
    ax.set_title("DC Voltage Error (lower = better)"); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(t_td3, iq_td3, "b-",  label="TD3", linewidth=1.5)
    ax.plot(t_pi,  iq_pi,  "r--", label="PI",  linewidth=1.5)
    ax.axhline(0, color="k", linestyle=":", linewidth=1, label="Reference (0A)")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("i_q (A)")
    ax.set_title("Q-axis Current (0 = unity PF)"); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(t_td3, id_td3, "b-",  label="TD3", linewidth=1.5)
    ax.plot(t_pi,  id_pi,  "r--", label="PI",  linewidth=1.5)
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("i_d (A)")
    ax.set_title("D-axis Current"); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path1 = f"{plot_dir}/steady_state_comparison.png"
    plt.savefig(path1, dpi=150); plt.close()
    print(f"[Eval] Saved -> {path1}")

    # =========================================================================
    # PLOT 2: Load Step Response
    # =========================================================================
    print("[Eval] Running load step response...")

    R_light = p["R_load_max"] * 0.8
    R_heavy = p["R_load_min"] * 1.2

    env_td3_step = TractionRectifierEnv(mode="eval")
    env_pi_step  = TractionRectifierEnv(mode="eval")
    pi.reset()

    safety.reset_stats()
    t_td3_s, v_td3_s, iq_td3_s = simulate_load_step(
        td3, env_td3_step, R_light, R_heavy, step_ms=50, total_ms=200,
        use_pi=False, safety=safety, seed=demo_seed)
    print(f"  {safety.summary()}")
    t_pi_s,  v_pi_s,  iq_pi_s  = simulate_load_step(
        pi,  env_pi_step,  R_light, R_heavy, step_ms=50, total_ms=200,
        use_pi=True, seed=demo_seed)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Load Step Response: {R_light:.0f}ohm -> {R_heavy:.0f}ohm at t=50ms",
                 fontsize=12)

    ax = axes[0]
    ax.plot(t_td3_s, v_td3_s, "b-",  label="TD3", linewidth=2)
    ax.plot(t_pi_s,  v_pi_s,  "r--", label="PI",  linewidth=2)
    ax.axhline(ref, color="k", linestyle=":", linewidth=1, label=f"Ref ({ref}V)")
    ax.axvline(50, color="gray", linestyle="--", linewidth=1, label="Load step")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("DC Voltage (V)")
    ax.set_title("DC Voltage Response"); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(t_td3_s, iq_td3_s, "b-",  label="TD3", linewidth=2)
    ax.plot(t_pi_s,  iq_pi_s,  "r--", label="PI",  linewidth=2)
    ax.axhline(0, color="k", linestyle=":", linewidth=1, label="Reference (0A)")
    ax.axvline(50, color="gray", linestyle="--", linewidth=1, label="Load step")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("i_q (A)")
    ax.set_title("Q-axis Current Response"); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path2 = f"{plot_dir}/load_step_response.png"
    plt.savefig(path2, dpi=150); plt.close()
    print(f"[Eval] Saved -> {path2}")

    # =========================================================================
    # PLOT 3: Robustness Sweep (Performance vs. Load)
    # =========================================================================
    print("[Eval] Running robustness sweep...")

    loads = np.linspace(p["R_load_min"], p["R_load_max"], 12)
    td3_v_errs, pi_v_errs   = [], []
    td3_iq_errs, pi_iq_errs = [], []

    env_sweep = TractionRectifierEnv(mode="eval")

    for R in loads:
        env_sweep.R_load = R
        obs, _ = env_sweep.reset(); env_sweep.R_load = R
        ep_ve, ep_iqe = [], []
        for _ in range(SIM["episode_steps"]):
            a = td3.select_action(obs, noise=False)
            obs, _, term, trunc, info = env_sweep.step(a)
            ep_ve.append(abs(info["V_dc_err"]))
            ep_iqe.append(abs(info["i_q_err"]))
            if term or trunc: break
        td3_v_errs.append(np.mean(ep_ve))
        td3_iq_errs.append(np.mean(ep_iqe))

        pi.reset()
        obs, _ = env_sweep.reset(); env_sweep.R_load = R
        ep_ve, ep_iqe = [], []
        for _ in range(SIM["episode_steps"]):
            a = pi.select_action(i_d=env_sweep.i_d, i_q=env_sweep.i_q,
                                 v_dc=env_sweep.v_dc)
            obs, _, term, trunc, info = env_sweep.step(a)
            ep_ve.append(abs(info["V_dc_err"]))
            ep_iqe.append(abs(info["i_q_err"]))
            if term or trunc: break
        pi_v_errs.append(np.mean(ep_ve))
        pi_iq_errs.append(np.mean(ep_iqe))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Robustness: Performance vs. Load Resistance", fontsize=12)

    ax = axes[0]
    ax.plot(loads, td3_v_errs, "b-o", label="TD3", linewidth=2, markersize=5)
    ax.plot(loads, pi_v_errs,  "r--s", label="PI", linewidth=2, markersize=5)
    ax.axvline(p["R_load_nom"], color="gray", linestyle=":", label="Nominal load")
    ax.set_xlabel("Load Resistance (ohm)"); ax.set_ylabel("Mean |V_dc_err| (V)")
    ax.set_title("DC Voltage Error vs. Load"); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(loads, td3_iq_errs, "b-o", label="TD3", linewidth=2, markersize=5)
    ax.plot(loads, pi_iq_errs,  "r--s", label="PI", linewidth=2, markersize=5)
    ax.axvline(p["R_load_nom"], color="gray", linestyle=":", label="Nominal load")
    ax.set_xlabel("Load Resistance (ohm)"); ax.set_ylabel("Mean |i_q_err| (A)")
    ax.set_title("Unity PF Error vs. Load"); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path3 = f"{plot_dir}/robustness_sweep.png"
    plt.savefig(path3, dpi=150); plt.close()
    print(f"[Eval] Saved -> {path3}")

    # =========================================================================
    # PLOT 4: THD Analysis
    # =========================================================================
    print("[Eval] Running THD analysis (20 AC cycles each)...")

    env_td3_thd = TractionRectifierEnv(mode="eval")
    env_pi_thd  = TractionRectifierEnv(mode="eval")
    pi.reset()

    safety.reset_stats()
    id_td3_long, iq_td3_long = run_long_episode(
        td3, env_td3_thd, n_ac_cycles=20, use_pi=False, safety=safety, seed=demo_seed)
    print(f"  {safety.summary()}")
    id_pi_long,  iq_pi_long  = run_long_episode(
        pi, env_pi_thd, n_ac_cycles=20, use_pi=True, seed=demo_seed)

    thd_td3 = compute_thd_from_episode(id_td3_long, iq_td3_long,
                                        dt=SIM["dt"], omega=p["omega"])
    thd_pi  = compute_thd_from_episode(id_pi_long,  iq_pi_long,
                                        dt=SIM["dt"], omega=p["omega"])

    print(f"  TD3: THD = {thd_td3['thd_percent']:.3f}% | "
          f"Fundamental = {thd_td3['fundamental_A']:.3f}A | "
          f"IEEE 519: {'PASS' if thd_td3['thd_limit_ok'] else 'FAIL'}")
    print(f"  PI:  THD = {thd_pi['thd_percent']:.3f}% | "
          f"Fundamental = {thd_pi['fundamental_A']:.3f}A | "
          f"IEEE 519: {'PASS' if thd_pi['thd_limit_ok'] else 'FAIL'}")

    print("\n" + thd_summary_table(thd_td3, thd_pi))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("THD Analysis: AC Input Current Quality\n"
                 "IEEE Std. 519-2014 Limit: THD_I < 5%", fontsize=12)

    plot_thd_analysis(thd_td3["i_ac"], thd_td3, dt=SIM["dt"],
                      label=f"TD3 (THD={thd_td3['thd_percent']:.2f}%)",
                      ax_time=axes[0, 0], ax_freq=axes[0, 1], color="blue")
    plot_thd_analysis(thd_pi["i_ac"], thd_pi, dt=SIM["dt"],
                      label=f"PI (THD={thd_pi['thd_percent']:.2f}%)",
                      ax_time=axes[1, 0], ax_freq=axes[1, 1], color="red")

    plt.tight_layout()
    path4 = f"{plot_dir}/thd_analysis.png"
    plt.savefig(path4, dpi=150); plt.close()
    print(f"[Eval] Saved -> {path4}")

    # =========================================================================
    # TABLE: Complete numerical comparison
    # =========================================================================
    def compute_metrics(t, v, ref_v):
        err     = v - ref_v
        abs_err = np.abs(err)
        ss_error    = np.mean(abs_err[-len(err)//5:])
        overshoot   = max(0, np.max(err))
        threshold   = 0.02 * ref_v
        settled_idx = next((i for i in range(len(abs_err)-10)
                            if np.all(abs_err[i:i+10] < threshold)), len(t)-1)
        return ss_error, overshoot, t[settled_idx]

    ss_td3, os_td3, st_td3 = compute_metrics(t_td3, v_td3, ref)
    ss_pi,  os_pi,  st_pi  = compute_metrics(t_pi,  v_pi,  ref)

    table = pd.DataFrame({
        "Metric": [
            "Steady-state V_dc error (V)",
            "Peak overshoot (V)",
            "2% settling time (ms)",
            "Mean |i_q| error (A)",
            "THD_I (%)",
            "Fundamental current RMS (A)",
            "IEEE 519 THD compliance",
            "Total episode reward",
        ],
        "TD3 Agent": [
            f"{ss_td3:.3f}", f"{os_td3:.3f}", f"{st_td3:.2f}",
            f"{np.mean(np.abs(iq_td3)):.4f}",
            f"{thd_td3['thd_percent']:.3f}", f"{thd_td3['fundamental_A']:.3f}",
            "PASS" if thd_td3['thd_limit_ok'] else "FAIL",
            f"{r_td3:.2f}",
        ],
        "PI Baseline": [
            f"{ss_pi:.3f}", f"{os_pi:.3f}", f"{st_pi:.2f}",
            f"{np.mean(np.abs(iq_pi)):.4f}",
            f"{thd_pi['thd_percent']:.3f}", f"{thd_pi['fundamental_A']:.3f}",
            "PASS" if thd_pi['thd_limit_ok'] else "FAIL",
            f"{r_pi:.2f}",
        ],
    })

    csv_path = f"{plot_dir}/comparison_table.csv"
    table.to_csv(csv_path, index=False)
    print(f"\n[Eval] Comparison Table:")
    print(table.to_string(index=False))
    print(f"\n[Eval] Saved -> {csv_path}")
    print(f"[Eval] All plots -> {plot_dir}/")

    # =========================================================================
    # PAIRED MONTE CARLO EVALUATION (publication-grade)
    # =========================================================================
    print("\n" + "=" * 60)
    print("  Paired Monte Carlo Evaluation (Common Random Numbers)")
    print("=" * 60)

    paired_monte_carlo_evaluation(
        td3               = td3,
        pi_ctrl           = pi,
        safety            = safety,
        seed_list         = EVAL["seed_list"],
        n_episodes_per_seed = EVAL["n_episodes"],
        report_dir        = report_dir,
        log_waveforms     = EVAL["log_waveforms"],
    )


if __name__ == "__main__":
    main()
