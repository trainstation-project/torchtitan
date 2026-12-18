#!/usr/bin/env bash
# Refresh the generated sections of the experiment log every 5 minutes while the driver of the run is
# alive, and for 30 minutes after it is gone (a restart by hand does not end the loop).
#   nohup ./watch_log.sh <run dir> [log file] >> /mnt/shared/shuo/logs/rl/log_refresh.log 2>&1 &
RUN_DIR=${1:?run dir}
LOG=${2:-/mnt/shared/shuo/RL_EXPERIMENT_LOG.md}
G=/mnt/shared/shuo/rl/grpo
PY=/mnt/shared/shuo/sft/.venv/bin/python
name=$(basename "$RUN_DIR")

exec 8>"$LOG.watch.lock"
flock -n 8 || { echo "another refresher holds $LOG.watch.lock"; exit 1; }

alive() {
  local d
  for d in /proc/[0-9]*; do
    [[ $(tr '\0' ' ' <"$d/cmdline" 2>/dev/null) == "bash ./run_grpo.sh " ]] || continue
    tr '\0' '\n' <"$d/environ" 2>/dev/null | grep -qx "RUN_NAME=$name" && return 0
  done
  return 1
}

gone=0
while (( gone < 6 )); do
  "$PY" "$G/update_log.py" --run-dir "$RUN_DIR" --log "$LOG" 8>&-
  if alive; then gone=0; else gone=$((gone + 1)); fi
  sleep 300 8>&-   # children must not keep the lock when this script is stopped
done
"$PY" "$G/update_log.py" --run-dir "$RUN_DIR" --log "$LOG" 8>&-
echo "$(date -u +%FT%TZ) driver of $name gone for 30 minutes; refresher ends"
