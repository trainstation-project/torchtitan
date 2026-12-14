#!/bin/bash
# Start a driver in this pod unless it is running or finished; prints DONE, GAVE_UP, RUNNING or STARTED.
#   ensure_driver.sh <log name> <driver script> [VAR=value ...]
# For a pod without a restarting command (a dev pod): call it periodically from outside, so that a run
# continues after the pod is replaced.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
NAME=$1; DRIVER=$2; shift 2
LOG=$R/logs/$NAME.drive.log; PIDF=$R/logs/$NAME.drive.pid
mkdir -p "$R/logs"
last=$(grep -E "^=== .*(all done|giving up)" "$LOG" 2>/dev/null | tail -1)
[[ $last == *"all done"* ]] && { echo DONE; exit 0; }
[[ $last == *"giving up"* && -z ${RETRY:-} ]] && { echo GAVE_UP; exit 0; }
pid=$(cat "$PIDF" 2>/dev/null)
if [[ -n $pid && -r /proc/$pid/cmdline ]] && tr "\0" " " < "/proc/$pid/cmdline" | grep -q "$DRIVER"; then echo RUNNING; exit 0; fi
env "$@" setsid nohup bash "$HERE/$DRIVER" >> "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
echo STARTED
