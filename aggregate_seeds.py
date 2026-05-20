"""
aggregate_seeds.py — Aggregate training logs across multiple seed runs.

PATCH (2026-04-18): publication-grade multi-seed analysis.

Reads training_log.json from results/logs_seed<N>/ produced by
  python train.py --seed <N> --run-tag seed<N>
and computes:
    • mean ± std of the eval-reward curve across seeds
    • the "best per seed" checkpoint reward (to report as max performance)
    • the final-10 plateau reward (to report as asymptotic performance)
    • produces aggregate_curves.png with median / IQR / individual traces

Usage:
    python aggregate_seeds.py --dir results --tags seed0,seed7,seed42,seed72,seed123
or, if log dirs are already populated with the usual naming:
    python aggregate_seeds.py --dir results --auto
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def discover_log_dirs(base_dir: str, tags: list[str] | None = None) -> list[Path]:
    """Find training_log.json files under base_dir/logs_<tag>/ for each tag."""
    base = Path(base_dir)
    if tags is not None:
        paths = [base / f"logs_{tag}" / "training_log.json" for tag in tags]
        return [p for p in paths if p.exists()]
    # auto-discover: anything matching logs_*/training_log.json
    return [Path(p) for p in sorted(glob.glob(str(base / "logs_*" / "training_log.json")))]


def load_log(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def align_curves(logs: list[dict], key: str = "eval_rewards") -> np.ndarray:
    """
    Align per-seed eval curves to a common length (truncate to shortest).
    Returns an array of shape (n_seeds, n_eval_points).
    """
    n_min = min(len(log[key]) for log in logs)
    return np.array([log[key][:n_min] for log in logs])


def summary_statistics(logs: list[dict], tags: list[str]) -> pd.DataFrame:
    """Compute per-seed summary stats (best, final-10 mean, final-10 std)."""
    rows = []
    for tag, log in zip(tags, logs):
        rewards = np.array(log["eval_rewards"])
        v_errs  = np.array(log["v_dc_errors"])
        iq_errs = np.array(log["iq_errors"])
        best_idx = int(np.argmax(rewards))
        final10 = rewards[-10:]
        rows.append({
            "seed_tag":        tag,
            "n_eval_points":   len(rewards),
            "best_reward":     float(rewards[best_idx]),
            "best_step":       int(log["eval_steps"][best_idx]),
            "best_V_err_V":    float(v_errs[best_idx]),
            "best_iq_err_A":   float(iq_errs[best_idx]),
            "final10_mean":    float(final10.mean()),
            "final10_std":     float(final10.std(ddof=1)),
        })
    return pd.DataFrame(rows)


def plot_aggregate_curves(logs: list[dict], tags: list[str], output_path: str):
    """Plot mean ± std envelope and individual seed traces."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Reward curves -------------------------------------------------------
    ax = axes[0]
    curves = align_curves(logs, "eval_rewards")
    steps  = logs[0]["eval_steps"][:curves.shape[1]]

    for i, (tag, curve) in enumerate(zip(tags, curves)):
        ax.plot(steps, curve, alpha=0.35, linewidth=1, label=tag)

    mean = curves.mean(axis=0)
    std  = curves.std(axis=0, ddof=1)
    ax.plot(steps, mean, "k-", linewidth=2.5, label="Mean (across seeds)")
    ax.fill_between(steps, mean - std, mean + std, alpha=0.18, color="gray",
                    label="±1 std")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Eval Episode Reward")
    ax.set_title(f"Aggregate Training Reward ({curves.shape[0]} seeds)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    # V_dc error curves ---------------------------------------------------
    ax = axes[1]
    v_curves = align_curves(logs, "v_dc_errors")
    for i, (tag, curve) in enumerate(zip(tags, v_curves)):
        ax.plot(steps, curve, alpha=0.35, linewidth=1, label=tag)
    v_mean = v_curves.mean(axis=0)
    v_std  = v_curves.std(axis=0, ddof=1)
    ax.plot(steps, v_mean, "k-", linewidth=2.5, label="Mean")
    ax.fill_between(steps, v_mean - v_std, v_mean + v_std, alpha=0.18, color="gray",
                    label="±1 std")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Mean |V_dc_err| (V)")
    ax.set_title("DC Voltage Tracking Error")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[Aggregate] Saved plot → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Aggregate TD3 training logs across seeds")
    parser.add_argument("--dir", type=str, default="results",
                        help="Base results dir containing logs_<tag>/")
    parser.add_argument("--tags", type=str, default=None,
                        help="Comma-separated run tags (e.g. seed0,seed7,...)")
    parser.add_argument("--auto", action="store_true",
                        help="Auto-discover every logs_*/ under --dir")
    parser.add_argument("--output", type=str, default="results/aggregate",
                        help="Output directory for aggregate plot + CSV")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if args.auto or args.tags is None:
        paths = discover_log_dirs(args.dir, tags=None)
        tags  = [p.parent.name.replace("logs_", "") for p in paths]
    else:
        tag_list = [t.strip() for t in args.tags.split(",") if t.strip()]
        paths    = discover_log_dirs(args.dir, tags=tag_list)
        tags     = [p.parent.name.replace("logs_", "") for p in paths]

    if not paths:
        raise SystemExit(f"No training_log.json files found under {args.dir}")

    print(f"[Aggregate] Loading {len(paths)} logs:")
    for p in paths:
        print(f"   • {p}")

    logs = [load_log(p) for p in paths]
    df   = summary_statistics(logs, tags)
    print("\n[Aggregate] Per-seed summary:")
    print(df.to_string(index=False))

    csv_path = os.path.join(args.output, "per_seed_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[Aggregate] Summary CSV → {csv_path}")

    # Aggregate-of-aggregates: the numbers that go in the paper's results table.
    agg_row = {
        "n_seeds":           len(tags),
        "best_reward_mean":  float(df["best_reward"].mean()),
        "best_reward_std":   float(df["best_reward"].std(ddof=1)),
        "final10_mean_mean": float(df["final10_mean"].mean()),
        "final10_mean_std":  float(df["final10_mean"].std(ddof=1)),
        "best_V_err_mean":   float(df["best_V_err_V"].mean()),
        "best_V_err_std":    float(df["best_V_err_V"].std(ddof=1)),
    }
    pd.DataFrame([agg_row]).to_csv(
        os.path.join(args.output, "aggregate_summary.csv"), index=False)
    print(f"[Aggregate] Aggregate summary → "
          f"{args.output}/aggregate_summary.csv")

    plot_path = os.path.join(args.output, "aggregate_curves.png")
    plot_aggregate_curves(logs, tags, plot_path)

    print(f"\n[Aggregate] Mean best reward across {len(tags)} seeds: "
          f"{agg_row['best_reward_mean']:.2f} ± {agg_row['best_reward_std']:.2f}")
    print(f"[Aggregate] Mean plateau (final 10 evals): "
          f"{agg_row['final10_mean_mean']:.2f} ± {agg_row['final10_mean_std']:.2f}")


if __name__ == "__main__":
    main()
