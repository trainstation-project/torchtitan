#!/usr/bin/env bash
# Start (or resume) the full model x benchmark sweep in the background.
# Safe to rerun after a preemption. Extra args go to `eval sweep`.
# Logs go to $EVAL_LOGS/sweep (default logs/sweep next to this package).
set -euo pipefail
cd "$(dirname "$0")/.."

export UV_LINK_MODE=copy
export HF_HUB_DISABLE_PROGRESS_BARS=1
LOG_DIR=${EVAL_LOGS:-logs}/sweep
mkdir -p "$LOG_DIR"

if pgrep -f -- "-m eval swee[p]" >/dev/null; then
  echo "a sweep is already running"; exit 1
fi
uv sync -q
nohup .venv/bin/python -m eval sweep "$@" >>"$LOG_DIR/sweep.log" 2>&1 &
echo "sweep pid $!, log: $LOG_DIR/sweep.log"
echo "progress: cd $(pwd) && .venv/bin/python -m eval status"
