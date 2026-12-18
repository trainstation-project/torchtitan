#!/usr/bin/env bash
# Keep the driver of one GRPO run alive while nobody is watching: when the driver is gone and the run
# is neither finished nor stopped on purpose, start it again (it continues from the last saved state).
#   nohup ./keep_running.sh <run name> >> /mnt/shared/shuo/logs/rl/keep_running.log 2>&1 &
# Ends by itself when <run>/STOP exists or the run has reached TOTAL_STEPS and its last validation.
# To stop the run after the current step: touch <run>/STOP (this script then ends too).
# To stop the run at once: stop this script first, then the driver.
RUN_NAME=${1:?run name}
G=/mnt/shared/shuo/rl/grpo
RUN_DIR=$G/runs/$RUN_NAME
LOG=/mnt/shared/shuo/logs/rl/$RUN_NAME.log
[[ -f $RUN_DIR/config.env ]] || { echo "no run at $RUN_DIR"; exit 1; }

say() { echo "$(date -u +%FT%TZ) $RUN_NAME: $*"; }

exec 7>"$RUN_DIR/keep_running.lock"
flock -n 7 || { say "another keep_running.sh holds the lock"; exit 1; }

alive() {
  local d
  for d in /proc/[0-9]*; do
    [[ $(tr '\0' ' ' <"$d/cmdline" 2>/dev/null) == "bash ./run_grpo.sh " ]] || continue
    tr '\0' '\n' <"$d/environ" 2>/dev/null | grep -qx "RUN_NAME=$RUN_NAME" && return 0
  done
  return 1
}

finished() {
  local total n
  total=$(sed -n 's/^TOTAL_STEPS=//p' "$RUN_DIR/config.env")
  n=$(cat "$RUN_DIR/state/LATEST" 2>/dev/null || echo 0)
  (( n >= total )) && grep -qs '"aime26/pass@1"' "$RUN_DIR/eval/step-$n/wandb_metrics.json"
}

say "watching (pid $$)"
starts=0; quick=0; last=0
while true; do
  [[ -f $RUN_DIR/STOP ]] && { say "STOP file present; ending"; exit 0; }
  if ! alive; then
    finished && { say "run finished; ending"; exit 0; }
    sleep 90 7>&-   # a driver that somebody is starting by hand right now
    if ! alive && [[ ! -f $RUN_DIR/STOP ]]; then
      now=$(date +%s)
      # A driver that dies within 30 minutes of its start has a problem that a restart may not cure:
      # wait longer each time (5, 10, ... 30 minutes) instead of spinning.
      if (( last > 0 && now - last < 1800 )); then quick=$((quick + 1)); else quick=0; fi
      if (( quick > 0 )); then
        wait_s=$(( quick * 300 )); (( wait_s > 1800 )) && wait_s=1800
        say "driver died $(( now - last )) s after its start ($quick in a row); waiting $wait_s s"
        sleep "$wait_s" 7>&-
        [[ -f $RUN_DIR/STOP ]] && continue
        alive && continue
      fi
      starts=$((starts + 1)); last=$(date +%s)
      say "driver not running at saved step $(cat "$RUN_DIR/state/LATEST" 2>/dev/null || echo 0); start $starts"
      echo "=== $(date -u +%FT%TZ) driver started again by keep_running.sh (start $starts) ===" >>"$LOG"
      (cd "$G" && RUN_NAME=$RUN_NAME nohup ./run_grpo.sh >>"$LOG" 2>&1 7>&- &)
    fi
  fi
  sleep 120 7>&-
done
