"""
train.py — Main training script for the TD3 replacement controller.

Run this to train your TD3 agent:
    python train.py                       # default seed from config
    python train.py --seed 42             # specific seed
    python train.py --seed 42 --run-tag seed42  # tagged output dirs

For a full multi-seed sweep (publication-grade):
    bash sweep_seeds.sh

What happens:
  1. Environment is created (single-phase traction rectifier simulation)
  2. TD3 agent is initialised (actor + 2 critics + 3 targets)
  3. Replay buffer is filled with random actions first (start_steps)
  4. Agent trains: collects experience, samples from buffer, updates networks
  5. Exploration noise decays linearly from 0.1 → 0.02 by step 375k, held flat after
  6. Every eval_interval steps: evaluate performance, save if improved
  7. Training curves + run_metadata.json saved to results/logs_<tag>/

Estimated time (CRH5 mode, CPU):
    ~60-90 minutes for 750,000 steps
"""

import os
import sys
import time
import random
import argparse
import numpy as np
import torch
import json
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (saves to file)
import matplotlib.pyplot as plt

from env import TractionRectifierEnv
from agent import TD3Agent, ReplayBuffer
from config import TD3 as TD3_CFG, TRAIN, SIM


def set_seed(seed: int):
    """
    Set all random seeds for full reproducibility.

    Seeds: Python random, NumPy, PyTorch CPU + GPU.
    Also locks cuDNN to its deterministic backend so conv results are
    bit-identical across runs — removes non-determinism as a confound
    when comparing seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Determinism for cuDNN conv backend (matters on GPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def evaluate_agent(agent: TD3Agent, env: TractionRectifierEnv,
                   n_episodes: int = 5) -> dict:
    """
    Run agent for n_episodes without exploration noise and compute metrics.

    Returns:
        dict with avg_reward, std_reward, avg_V_dc_err_V, avg_i_q_err_A
    """
    rewards = []
    v_errors = []
    iq_errors = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0.0
        ep_v_errs = []
        ep_iq_errs = []
        done = False

        while not done:
            action = agent.select_action(obs, noise=False)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            ep_v_errs.append(abs(info["V_dc_err"]))
            ep_iq_errs.append(abs(info["i_q_err"]))

        rewards.append(episode_reward)
        v_errors.append(np.mean(ep_v_errs))
        iq_errors.append(np.mean(ep_iq_errs))

    return {
        "avg_reward":      np.mean(rewards),
        "std_reward":      np.std(rewards),
        "avg_V_dc_err_V":  np.mean(v_errors),    # Mean absolute DC voltage error
        "avg_i_q_err_A":   np.mean(iq_errors),   # Mean absolute q-current error
    }


def plot_training_curves(log: dict, save_dir: str):
    """Save training curve plots to disk."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("TD3 Training Curves — Traction Rectifier Controller", fontsize=13)

    # Average episode reward
    ax = axes[0, 0]
    ax.plot(log["eval_steps"], log["eval_rewards"], "b-o", markersize=3)
    ax.fill_between(log["eval_steps"],
                    np.array(log["eval_rewards"]) - np.array(log["eval_std"]),
                    np.array(log["eval_rewards"]) + np.array(log["eval_std"]),
                    alpha=0.2, color="blue")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Avg Episode Reward")
    ax.set_title("Training Reward (higher = better)")
    ax.grid(True, alpha=0.3)

    # DC voltage error
    ax = axes[0, 1]
    ax.plot(log["eval_steps"], log["v_dc_errors"], "r-o", markersize=3)
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Mean |V_dc_err| (V)")
    ax.set_title("DC Voltage Tracking Error (lower = better)")
    ax.grid(True, alpha=0.3)

    # Critic loss
    ax = axes[1, 0]
    if log["critic_losses"]:
        losses = np.array(log["critic_losses"])
        # Downsample to at most 5000 points to keep file small
        stride = max(1, len(losses) // 5000)
        ax.semilogy(losses[::stride], alpha=0.7)
        ax.set_xlabel(f"Training Updates (×{stride})" if stride > 1 else "Training Updates")
        ax.set_ylabel("Critic Loss (log scale)")
        ax.set_title("Critic Loss")
        ax.grid(True, alpha=0.3)

    # Q-axis current error
    ax = axes[1, 1]
    ax.plot(log["eval_steps"], log["iq_errors"], "g-o", markersize=3)
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Mean |i_q_err| (A)")
    ax.set_title("Q-axis Current Error — Unity PF (lower = better)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_curves.png", dpi=150)
    plt.close()
    print(f"[Train] Curves saved → {save_dir}/training_curves.png")


def main():
    # ── Parse CLI args ────────────────────────────────────────────────────────
    # Per-run seed override enables seed sweeps (sweep_seeds.sh) without editing
    # config.py. run-tag appends a suffix to output dirs so sweeps don't collide.
    parser = argparse.ArgumentParser(description="TD3 traction rectifier controller")
    parser.add_argument("--seed", type=int, default=TRAIN["seed"],
                        help="Random seed (overrides config.TRAIN['seed'])")
    parser.add_argument("--run-tag", type=str, default=None,
                        help="Optional suffix appended to model/log/plot dirs "
                             "(e.g. 'seed42' → 'results/models_seed42/')")
    args = parser.parse_args()

    seed = args.seed
    tag  = f"_{args.run_tag}" if args.run_tag else ""
    model_dir = TRAIN["model_dir"] + tag
    log_dir   = TRAIN["log_dir"]   + tag
    plot_dir  = TRAIN["plot_dir"]  + tag

    # ── Setup ─────────────────────────────────────────────────────────────────
    set_seed(seed)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir,   exist_ok=True)
    os.makedirs(plot_dir,  exist_ok=True)

    print("=" * 60)
    print("  TD3 Replacement Controller — Traction Rectifier")
    print(f"  Seed: {seed}  |  Tag: {args.run_tag or 'default'}")
    print("=" * 60)

    # ── Create environments ───────────────────────────────────────────────────
    train_env = TractionRectifierEnv(mode="train")
    eval_env  = TractionRectifierEnv(mode="eval")

    # Seed the environments' RNGs explicitly so the sequence of initial
    # conditions and load-step draws is a deterministic function of `seed`.
    # Offset eval_env's seed so training and eval distributions don't correlate.
    train_env.reset(seed=seed)
    eval_env.reset(seed=seed + 10_000)

    state_dim  = train_env.observation_space.shape[0]   # 5: V_err, ∫V_err, i_q_err, ∫i_q_err, i_d
    action_dim = train_env.action_space.shape[0]         # 2: u_abd_norm, u_abq_norm
    print(f"[Init] State dim: {state_dim}, Action dim: {action_dim}")

    # ── Create agent and replay buffer ────────────────────────────────────────
    agent  = TD3Agent(state_dim=state_dim, action_dim=action_dim)
    buffer = ReplayBuffer(state_dim, action_dim, TD3_CFG["buffer_size"])

    summary = agent.get_network_summary()
    print(f"[Init] Actor params:  {summary['actor_params']:,}")
    print(f"[Init] Critic params: {summary['critic1_params']:,} × 2")
    print(f"[Init] Total params:  {summary['actor_params'] + 2*summary['critic1_params']:,}")

    # ── Training log ──────────────────────────────────────────────────────────
    log = {
        "eval_steps":    [],
        "eval_rewards":  [],
        "eval_std":      [],
        "v_dc_errors":   [],
        "iq_errors":     [],
        "critic_losses": [],
    }
    best_reward = -np.inf

    # ── Noise decay schedule ──────────────────────────────────────────────────
    # Linear decay: noise_start → noise_final by step noise_decay_end.
    # Held flat at noise_final after noise_decay_end to prevent end-of-training
    # perturbations from pushing a converged policy off its best weights.
    noise_start      = TD3_CFG["explore_noise"]
    noise_final      = TD3_CFG.get("explore_noise_final", noise_start)
    noise_decay_end  = TD3_CFG.get("noise_decay_end_step", TRAIN["total_steps"])
    noise_total_steps = max(1, noise_decay_end - TD3_CFG["start_steps"])

    # ── One-shot LR decay ─────────────────────────────────────────────────────
    # Halves actor + both critic LRs once at lr_decay_step.
    # Stabilises late-training gradient updates after the policy has converged.
    lr_decay_step    = TD3_CFG.get("lr_decay_step", None)
    lr_decay_factor  = TD3_CFG.get("lr_decay_factor", 1.0)
    lr_decay_applied = False

    total_steps = TRAIN["total_steps"]
    print(f"\n[Train] Starting {total_steps:,} environment steps...")
    print(f"[Train] Noise: {noise_start:.3f} → {noise_final:.3f} by step {noise_decay_end:,}, "
          f"held flat after")
    if lr_decay_step and lr_decay_factor != 1.0:
        print(f"[Train] LR decay: actor/critic × {lr_decay_factor:.2f} at step {lr_decay_step:,}")
    print()

    # ── Main training loop ────────────────────────────────────────────────────
    obs, _ = train_env.reset()
    episode_reward = 0.0
    episode_num    = 0
    t_start        = time.time()

    for step in range(1, total_steps + 1):

        # ── Action selection ───────────────────────────────────────────────
        if step < TD3_CFG["start_steps"]:
            # Pure exploration: random actions from uniform distribution
            action = train_env.action_space.sample()
        else:
            # Linear noise decay: set override on the agent before calling
            progress = min(1.0, (step - TD3_CFG["start_steps"]) / noise_total_steps)
            current_noise = noise_start + progress * (noise_final - noise_start)
            agent.override_explore_noise(current_noise)
            action = agent.select_action(obs, noise=True)

        # ── Environment step ───────────────────────────────────────────────
        next_obs, reward, terminated, truncated, info = train_env.step(action)
        done = terminated or truncated

        # Store transition (use 'terminated' for done mask, not truncated)
        buffer.add(obs, action, reward, next_obs, float(terminated))

        obs = next_obs
        episode_reward += reward

        if done:
            episode_num += 1
            obs, _ = train_env.reset()
            episode_reward = 0.0

        # ── Curriculum: linearly ramp load-step probability ───────────────
        # Ramps from 0 → load_step_prob_max between curriculum_start and
        # curriculum_end. Capped at prob_max=0.85 (not 1.0) to keep 15% of
        # episodes disturbance-free and prevent catastrophic forgetting.
        c_start  = TRAIN["load_step_curriculum_start"]
        c_end    = TRAIN["load_step_curriculum_end"]
        prob_max = TRAIN.get("load_step_prob_max", 1.0)
        if c_start <= step <= c_end:
            new_prob = prob_max * (step - c_start) / (c_end - c_start)
            train_env.load_step_probability = new_prob
            if step == c_start:
                print(f"\n[Curriculum] Step {step:,}: ramp started "
                      f"(0% → {int(prob_max*100)}% over {(c_end-c_start)//1000}k steps)\n")
            elif step == c_end:
                print(f"\n[Curriculum] Step {step:,}: ramp complete at "
                      f"{int(prob_max*100)}% (capped for buffer diversity)\n")

        # ── One-shot LR decay ──────────────────────────────────────────────
        if (lr_decay_step is not None
                and not lr_decay_applied
                and step >= lr_decay_step):
            for g in agent.actor_opt.param_groups:
                g["lr"] *= lr_decay_factor
            for g in agent.critic1_opt.param_groups:
                g["lr"] *= lr_decay_factor
            for g in agent.critic2_opt.param_groups:
                g["lr"] *= lr_decay_factor
            lr_decay_applied = True
            new_lr = agent.actor_opt.param_groups[0]["lr"]
            print(f"\n[LR Decay] Step {step:,}: actor/critic LRs halved → {new_lr:.2e}\n")

        # ── Training updates ───────────────────────────────────────────────
        if step >= TD3_CFG["update_after"] and step % TD3_CFG["update_every"] == 0:
            for _ in range(TD3_CFG["update_every"]):
                train_log = agent.train(buffer)
                log["critic_losses"].append(train_log["critic_loss"])

        # ── Periodic evaluation ────────────────────────────────────────────
        if step % TRAIN["eval_interval"] == 0:
            metrics = evaluate_agent(agent, eval_env, TRAIN["eval_episodes"])
            log["eval_steps"].append(step)
            log["eval_rewards"].append(metrics["avg_reward"])
            log["eval_std"].append(metrics["std_reward"])
            log["v_dc_errors"].append(metrics["avg_V_dc_err_V"])
            log["iq_errors"].append(metrics["avg_i_q_err_A"])

            elapsed = time.time() - t_start
            fps = step / elapsed

            print(f"Step {step:7,}/{total_steps:,} | "
                  f"Ep {episode_num:4d} | "
                  f"Reward: {metrics['avg_reward']:8.2f} ± {metrics['std_reward']:.1f} | "
                  f"V_err: {metrics['avg_V_dc_err_V']:6.2f}V | "
                  f"iq_err: {metrics['avg_i_q_err_A']:5.3f}A | "
                  f"FPS: {fps:.0f}")

            # Save best model
            if metrics["avg_reward"] > best_reward:
                best_reward = metrics["avg_reward"]
                agent.save(f"{model_dir}/best")
                print(f"           ★ New best reward: {best_reward:.2f} — model saved")

        # ── Periodic checkpoint ────────────────────────────────────────────
        if step % TRAIN["save_interval"] == 0:
            agent.save(f"{model_dir}/step_{step}")
            plot_training_curves(log, plot_dir)

    # ── Final save ────────────────────────────────────────────────────────────
    agent.save(f"{model_dir}/final")
    plot_training_curves(log, plot_dir)

    # Save log as JSON — convert numpy types to plain Python for serialisation
    def _serialisable(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(f"{log_dir}/training_log.json", "w") as f:
        json.dump(log, f, indent=2, default=_serialisable)

    # Save run metadata so aggregate_seeds.py can reproduce the run without
    # re-reading config.py (which may have changed since the run started).
    with open(f"{log_dir}/run_metadata.json", "w") as f:
        json.dump({
            "seed":          seed,
            "run_tag":       args.run_tag,
            "total_steps":   total_steps,
            "explore_noise": {"start": noise_start, "final": noise_final,
                              "decay_end_step": noise_decay_end},
            "curriculum":    {"start": c_start, "end": c_end, "prob_max": prob_max},
            "lr_decay":      {"step": lr_decay_step, "factor": lr_decay_factor,
                              "applied": lr_decay_applied},
            "best_reward":   float(best_reward),
        }, f, indent=2)

    elapsed = time.time() - t_start
    print(f"\n[Done] Training complete in {elapsed/60:.1f} minutes.")
    print(f"[Done] Best reward: {best_reward:.2f}")
    print(f"[Done] Models  → {model_dir}/")
    print(f"[Done] Plots   → {plot_dir}/")
    print(f"[Done] Log     → {log_dir}/training_log.json")


if __name__ == "__main__":
    main()
