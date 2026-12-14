#!/bin/bash
# Start queue.sh on a queue directory in this pod unless it is running, has nothing pending, or its last item
# failed; prints EMPTY, FAILED, RUNNING or STARTED. For a pod without a restarting command (a dev pod): call it
# periodically from outside, so that the queue continues after the pod is replaced. RETRY=1 restarts after a failure.
#   ensure_queue.sh <queue dir>
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
Q=${1:?queue dir}
mkdir -p "$Q/pending" "$Q/done"
ls "$Q/pending"/*.sh > /dev/null 2>&1 || { echo EMPTY; exit 0; }
pid=$(cat "$Q/queue.pid" 2>/dev/null)
if [[ -n $pid && -r /proc/$pid/cmdline ]] && tr "\0" " " < "/proc/$pid/cmdline" | grep -q "queue.sh"; then echo RUNNING; exit 0; fi
last=$(tail -1 "$Q/queue.log" 2>/dev/null)
[[ $last =~ exit\ [1-9] && -z ${RETRY:-} ]] && { echo FAILED; exit 0; }
setsid nohup bash "$HERE/queue.sh" "$Q" > /dev/null 2>&1 < /dev/null &
echo $! > "$Q/queue.pid"
echo STARTED
