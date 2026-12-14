#!/bin/bash
# Stop a run started with run.sh (or the segment a driver is training):  stop.sh <run name>
# Ends run.sh, the launcher and the trainer ranks under it. Stop a driver first (kill its PID), or it relaunches.
SFT_ROOT=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
pid=$(cat "$SFT_ROOT/runs/$1/run.pid" 2>/dev/null) || { echo "no run.pid for $1"; exit 1; }
tree() { local c; for c in $(pgrep -P "$1"); do tree "$c"; done; echo "$1"; }
[[ -d /proc/$pid ]] || { echo "$1 is not running (pid $pid)"; exit 0; }
pids=$(tree "$pid")
kill $pids 2>/dev/null
for _ in $(seq 20); do
  alive=0; for p in $pids; do [[ -d /proc/$p && $(cut -d" " -f3 /proc/$p/stat 2>/dev/null) != Z ]] && alive=1; done
  (( alive )) || { echo "stopped $1"; exit 0; }
  sleep 2
done
kill -9 $pids 2>/dev/null; echo "killed $1"
