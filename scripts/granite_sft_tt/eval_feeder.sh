#!/bin/bash
# Feed an eval queue from the training runs, so that training does not wait for evals: for every run and step
# of the plan, once the step's HF export exists, write an eval item into <queue dir>/pending (queue.sh on an
# eval node runs them). With export=yes the feeder exports the step itself from the run's checkpoint while
# training goes on (Granite 4.2 chat format runs: tokenizer and template of the chatml model folder); a
# checkpoint stays on disk for two checkpoint intervals, so the feeder must be running when it appears.
# A run with the file runs/<run>/EVAL_ELSEWHERE is not evaluated by its own driver.
#
#   eval_feeder.sh <queue dir>       stops when <queue dir>/STOP exists
#
# <queue dir>/plan.txt, one run per line (read again every minute):
#   <run> <reasoning benchmarks, or -> <IFEval and IFBench: yes|no> <export: yes|no> <step> [<step> ...]
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SFT_ROOT=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
REPO=$(cd "$HERE/../.." && pwd); W=$SFT_ROOT/work
ASSETS=${SFT_ASSETS:-$W/models/granite-4.1-3b-base-chatml}
Q=${1:?queue dir}
mkdir -p "$Q/pending" "$Q/done" "$Q/failed"
log() { echo "$(date -u +%FT%TZ) $*"; }
log "feeder started on $(hostname)"
while [[ ! -f $Q/STOP ]]; do
  while read -r run bench ifev exp steps; do
    [[ -z $run || $run == \#* ]] && continue
    RUN_DIR=$SFT_ROOT/runs/$run
    for s in $steps; do
      compgen -G "$Q/*/*-$run-step-$s.sh" > /dev/null && continue
      hf=$RUN_DIR/hf/step-$s; ck=$RUN_DIR/checkpoint/step-$s
      if [[ ! -f $hf/config.json ]]; then
        # Export it here unless the run's driver is doing so (it starts within a minute of the checkpoint).
        [[ $exp == yes && -f $ck/.metadata && ! -e $hf.tmp ]] || continue
        (( $(date +%s) - $(stat -c %Y "$ck/.metadata") >= 180 )) || continue
        log "exporting $run step $s"
        rm -rf "$hf.feeder.tmp"
        if (. "$HERE/env.sh" && ROCR_VISIBLE_DEVICES= python "$HERE/export_native.py" "$ck" "$hf.feeder.tmp" "$ASSETS" --template keep) > "$Q/export-$run-step-$s.log" 2>&1 \
            && python3 -I "$REPO/scripts/skyrl/finalize_export.py" "$hf.feeder.tmp" "$ASSETS" >> "$Q/export-$run-step-$s.log" 2>&1 \
            && [[ ! -e $hf ]] && mv "$hf.feeder.tmp" "$hf"; then
          log "exported $run step $s"
        else
          log "export of $run step $s FAILED (see $Q/export-$run-step-$s.log)"; rm -rf "$hf.feeder.tmp"; continue
        fi
      fi
      item=$Q/pending/$(date +%s)-$run-step-$s.sh
      {
        echo "# eval of $run step $s (written by eval_feeder.sh); log: $SFT_ROOT/logs/eval-$run-step-$s.log"
        echo "R=$SFT_ROOT; REPO=$REPO; W=\$R/work; RUN_DIR=\$R/runs/$run; rc=0"
        echo "{"
        echo "  echo \"=== \$(date -u +%FT%TZ) eval of $run step $s on \$(hostname) ===\""
        if [[ $bench != - ]]; then
          echo "  (cd \$REPO/post_train_eval/reasoning && HF_HOME=\$W/hf .venv/bin/python -m eval prepare --benchmarks $bench) && \\"
          echo "  EVAL_WORKER=1 SFT_WORK=\$W SFT_EVAL_DIR=\$REPO/post_train_eval/reasoning HF_HOME=\$W/hf WANDB_KEY_FILE=/nonexistent \\"
          echo "    GPU=0,1,2,3,4,5,6,7 DP=8 CONCURRENCY=150 PARALLEL_BENCH=1 KEEP_HF=1 BENCHMARKS=$bench \\"
          echo "    bash \$REPO/scripts/granite_reasoning_sft/eval_ckpt.sh \$RUN_DIR $s || rc=1"
        fi
        if [[ $ifev == yes ]]; then
          echo "  EVAL_WORKER=1 bash $HERE/eval_if.sh \$RUN_DIR/eval-if $run-step-$s:\$RUN_DIR/hf/step-$s || rc=1"
        fi
        echo "  echo \"=== \$(date -u +%FT%TZ) eval of $run step $s done, rc \$rc ===\""
        echo "} >> \$R/logs/eval-$run-step-$s.log 2>&1"
        echo "exit \$rc"
      } > "$item.tmp" && mv "$item.tmp" "$item"
      log "queued $(basename "$item")"
      sleep 1
    done
  done < "$Q/plan.txt"
  sleep 60
done
log "feeder stopped (STOP)"
