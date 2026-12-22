#!/bin/bash
# run.sh in a loop: after a crash, start again from the newest checkpoint of the run.
#   run_loop.sh <run name> <data folder> [torchtitan args...]
# Stops when the run finishes, after MAX_RESTARTS restarts, or after 3 failures in a row that each came within
# 20 minutes of their start (something is broken, not flaky).
cd /mnt/shared/charlie/phase3
RUN=$1
quick=0
for attempt in $(seq 0 ${MAX_RESTARTS:-30}); do
    start=$(date +%s)
    bash run.sh "$@" && { echo "=== $(date -u +%FT%TZ) run finished" >> logs/$RUN.log; exit 0; }
    took=$(( $(date +%s) - start ))
    if (( took < 1200 )); then quick=$((quick + 1)); else quick=0; fi
    echo "=== $(date -u +%FT%TZ) attempt $attempt failed after ${took}s (quick failures in a row: $quick)" >> logs/$RUN.log
    (( quick >= 3 )) && { echo "=== giving up" >> logs/$RUN.log; exit 1; }
    sleep 60
done
exit 1
