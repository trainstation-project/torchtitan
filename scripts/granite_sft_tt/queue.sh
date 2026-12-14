#!/bin/bash
# Run the items of a queue directory one after the other:
#   queue.sh <dir>     items are <dir>/pending/*.sh, run in name order with bash; a finished item moves to done/.
# Meant as the command of a Job on a preemptible node: the drivers resume from disk, so after a preemption
# the new pod reruns the same item, and when the queue is empty the Job completes and releases the node.
# An item that fails stays in pending/ and stops the queue (exit 1). Items can be added while it runs.
# QUEUE_KEEP_GOING=1: a failed item moves to failed/ and the queue goes on.
# QUEUE_WAIT=1: an empty queue waits for new items; it exits once <dir>/STOP exists and nothing is pending.
Q=${1:?queue dir}
mkdir -p "$Q/pending" "$Q/done"
child=
trap '[[ -n $child ]] && pkill -TERM -P $child; [[ -n $child ]] && kill $child 2>/dev/null; exit 143' TERM
while true; do
  item=$(ls "$Q/pending"/*.sh 2>/dev/null | sort | head -1)
  if [[ -z $item ]]; then
    if [[ -n ${QUEUE_WAIT:-} && ! -f $Q/STOP ]]; then sleep 30 & child=$!; wait $child; child=; continue; fi
    echo "=== $(date -u +%FT%TZ) queue empty ===" >> "$Q/queue.log"; exit 0
  fi
  echo "=== $(date -u +%FT%TZ) start $(basename "$item") on $(hostname) ===" >> "$Q/queue.log"
  bash "$item" & child=$!
  wait $child; rc=$?; child=
  echo "=== $(date -u +%FT%TZ) $(basename "$item") exit $rc ===" >> "$Q/queue.log"
  if (( rc == 0 )); then mv "$item" "$Q/done/"
  elif [[ -n ${QUEUE_KEEP_GOING:-} ]]; then mkdir -p "$Q/failed"; mv "$item" "$Q/failed/"
  else exit 1; fi
done
