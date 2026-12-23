#!/usr/bin/env bash
# Run the eval client in the background with a log file.
# Safe to rerun after a preemption: finished samples and scores are skipped.
#
#   scripts/run_eval.sh --benchmarks aime25,aime26,lcb_v6 --model <served-name> [more args]
#
# Env knobs: LOG_DIR (default: $EVAL_LOGS, else logs/ next to this package),
# EVAL_OUTPUT (default eval_runs/), HF_HOME and UV_CACHE_DIR (point them at a
# persistent disk on preemptible nodes).
set -euo pipefail
cd "$(dirname "$0")/.."

export UV_LINK_MODE=copy
LOG_DIR=${LOG_DIR:-${EVAL_LOGS:-logs}}
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/eval_$(date -u +%Y%m%d_%H%M%S).log
ln -sfn "$LOG" "$LOG_DIR/eval_latest.log"

nohup uv run python -m eval run "$@" >"$LOG" 2>&1 &
echo "eval pid $!, log: $LOG"
