#!/usr/bin/env bash
# Screen problems with one policy on all 8 GPUs: start the same vLLM server as the rollouts of
# run_grpo.sh (same context, parser, batch limits), run screen.py over LIST, stop the server.
#   LIST=<problems.jsonl> OUT=<dir> nohup ./screen.sh >> <log> 2>&1 &
# Refuses to start while a GRPO driver is alive (both need all GPUs and the same port). Rerunning the
# same command continues: screen.py skips the problems that already have outcomes.
set -uo pipefail
LIST=${LIST:?set LIST}
OUT=${OUT:?set OUT}
MODEL_DIR=${MODEL_DIR:-/mnt/shared/shuo/sft/runs/granite41-3b-MB3-math-speciale-k4-4800-32k/hf/step-4800}
G=/mnt/shared/shuo/rl/grpo
EVAL=/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning
PORT=8200
NAME=${NAME:-screen-policy}
ROLLOUT_CONTEXT=${ROLLOUT_CONTEXT:-32768}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-320}
VLLM_MEM=${VLLM_MEM:-0.75}
CONCURRENCY=${CONCURRENCY:-2560}
mkdir -p "$OUT/logs"

exec 9>"$OUT/screen.lock"
flock -n 9 || { echo "another screen.sh holds $OUT/screen.lock"; exit 1; }
say() { echo "=== $(date -u +%FT%TZ) $* ==="; }
for d in /proc/[0-9]*; do
  [[ $(tr '\0' ' ' <"$d/cmdline" 2>/dev/null) == "bash ./run_grpo.sh " ]] && { say "a GRPO driver is alive (pid ${d#/proc/}); not starting"; exit 1; }
done
max_used_gib() {
  rocm-smi --showmeminfo vram 2>/dev/null | awk -F': ' '/Total Used Memory/ {v=$NF/2^30; n++; if (v>m) m=v} END {if (n) printf "%d\n", m; else print 999}'
}
wait_mem_below() {  # GiB, seconds
  local i
  for ((i = 0; i < $2; i += 5)); do (( $(max_used_gib) < $1 )) && return 0; sleep 5; done
  echo "GPU memory still above $1 GiB after $2 s (now $(max_used_gib))"; return 1
}
stop_server() { PORT=$PORT "$EVAL/scripts/serve_vllm.sh" stop >/dev/null 2>&1; }
trap stop_server EXIT
trap 'exit 1' INT TERM

[[ -f $MODEL_DIR/config.json && -s $LIST ]] || { say "missing $MODEL_DIR/config.json or $LIST"; exit 1; }
say "screening $(wc -l <"$LIST") problems of $LIST with $MODEL_DIR -> $OUT"
rc=1
for attempt in 1 2 3; do
  stop_server
  wait_mem_below 8 600 || { say "GPUs are not free"; exit 1; }
  if NAME=$NAME PORT=$PORT MAX_MODEL_LEN=$ROLLOUT_CONTEXT REASONING_PARSER=deepseek_r1 LOG_DIR=$OUT/logs \
      "$EVAL/scripts/serve_vllm.sh" "$MODEL_DIR" --gpu-memory-utilization "$VLLM_MEM" \
      --max-num-seqs "$MAX_NUM_SEQS" 9>&-; then
    # shellcheck disable=SC2086
    (cd "$EVAL" && .venv/bin/python "$G/screen.py" --list "$LIST" --out "$OUT" --model "$NAME" \
      --base-url "http://127.0.0.1:$PORT/v1" --concurrency "$CONCURRENCY" ${SCREEN_ARGS:-}) >>"$OUT/logs/screen.log" 2>&1
    rc=$?
    curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:num_preemptions_total/ {s+=$2} END {print "preemptions " s+0}' >>"$OUT/logs/screen.log"
  else
    say "the server did not start (attempt $attempt)"; rc=1
  fi
  stop_server
  (( rc == 0 )) && break
  say "attempt $attempt ended with code $rc"
  sleep 60
done
wait_mem_below 8 300
if (( rc == 0 )); then touch "$OUT/DONE"; say "screening finished"; else say "screening failed (code $rc); needs a look"; fi
exit $rc
