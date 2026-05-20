#!/usr/bin/env bash
# sweep_seeds.sh — train the TD3 controller across a fixed seed list.
#
# PATCH (2026-04-18): publication-grade multi-seed training helper.
#
# This script runs train.py sequentially for each seed in SEEDS, tagging the
# output directories so aggregate_seeds.py can find them afterwards.
#
# Usage (from traction_rl_controller/):
#     bash sweep_seeds.sh                # default 5-seed sweep
#     bash sweep_seeds.sh 0 7 11 17 23   # custom seed list
#
# After the sweep completes:
#     python aggregate_seeds.py --auto
# to produce the aggregate reward curve and per-seed summary CSV that
# underpin the "mean ± std" numbers in the paper's results table.

set -euo pipefail

# Default sweep (matches EVAL["seed_list"] from config.py for maximum alignment
# between training-seed variance and evaluation-seed variance).
if [ "$#" -gt 0 ]; then
    SEEDS=("$@")
else
    SEEDS=(0 7 42 72 123)
fi

PYTHON_BIN=${PYTHON_BIN:-python}

echo "========================================================"
echo "  TD3 traction rectifier seed sweep"
echo "  Seeds: ${SEEDS[*]}"
echo "  Python: ${PYTHON_BIN}"
echo "========================================================"

for seed in "${SEEDS[@]}"; do
    tag="seed${seed}"
    echo ""
    echo "--------------------------------------------------------"
    echo "  [Sweep] Starting seed=${seed}  (tag=${tag})"
    echo "  [Sweep] $(date -Iseconds)"
    echo "--------------------------------------------------------"

    "${PYTHON_BIN}" train.py --seed "${seed}" --run-tag "${tag}"

    echo "[Sweep] Completed seed=${seed}  (tag=${tag})"
done

echo ""
echo "========================================================"
echo "  All seeds complete.  Run aggregate:"
echo "    ${PYTHON_BIN} aggregate_seeds.py --auto"
echo "========================================================"
