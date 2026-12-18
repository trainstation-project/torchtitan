#!/usr/bin/env bash
# GRPO on all 8 GPUs: rollouts with vLLM, then policy updates, in turns; AIME validation every
# EVAL_EVERY steps with the reference eval (eval_ckpt.sh: 131072 context, 5 samples).
#
#   RUN_NAME=<name> [TOTAL_STEPS=..] nohup ./run_grpo.sh >> <log> 2>&1 &
#
# One step N:  trainer publishes policy-N (bf16) in /dev/shm -> vLLM serves it -> rollout.py samples
# groups until TARGET_GROUPS of them are informative (dynamic sampling as in DAPO: the batch is filled
# and cut to exactly that size) -> vLLM stops -> trainer updates the fp32 weights -> policy-(N+1).
# OVERLONG=exclude: an answer cut at the context limit is neither graded nor trained on (rollout.py and
# trainer.py get the same setting); OVERLONG=wrong counts it as a wrong answer.
# The trainer stays in GPU memory between steps; it saves its state every SAVE_EVERY steps and leaves at
# eval points so that the validation has the GPUs to itself.
# Settings are frozen in <run>/config.env at the first launch. Rerunning the same command after a crash
# or preemption continues from the last saved state. `touch <run>/STOP` ends the run after the current
# step, with the state saved. NO_EVAL=1 skips the validations (smoke tests).
set -uo pipefail
RUN_NAME=${RUN_NAME:?set RUN_NAME}
G=/mnt/shared/shuo/rl/grpo
RUN_DIR=$G/runs/$RUN_NAME
SHM=/dev/shm/grpo/$RUN_NAME
EVAL=/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning
SFT=/mnt/shared/shuo/sft
LOGS=$RUN_DIR/logs
PORT=8200   # not 8000: other jobs on this pod use the default port and its pid file
mkdir -p "$RUN_DIR/rollouts" "$RUN_DIR/state" "$LOGS" "$SHM"

exec 9>"$RUN_DIR/driver.lock"
flock -n 9 || { echo "another driver holds $RUN_DIR/driver.lock"; exit 1; }

if [[ ! -f $RUN_DIR/config.env ]]; then
  cat >"$RUN_DIR/config.env" <<EOF
TOTAL_STEPS=${TOTAL_STEPS:-30}
EVAL_EVERY=${EVAL_EVERY:-10}
SAVE_EVERY=${SAVE_EVERY:-5}
POOL=${POOL:-/mnt/shared/shuo/rl/math_rl_set.jsonl}
INIT=${INIT:-$G/init/mb3-step4800-fp32}
GROUP_SIZE=${GROUP_SIZE:-16}
TARGET_GROUPS=${TARGET_GROUPS:-128}
MAX_GROUPS=${MAX_GROUPS:-${TARGET_GROUPS:-128}}
MIN_FRAC=${MIN_FRAC:-1.0}
MAX_WAVES=${MAX_WAVES:-10}
WAVE_MARGIN=${WAVE_MARGIN:-2.0}
OVERLONG=${OVERLONG:-exclude}
MB_PROMPTS=${MB_PROMPTS:-16}
P_INIT=${P_INIT:-0.5}
LR=${LR:-1e-6}
CLIP_LOW=${CLIP_LOW:-0.2}
CLIP_HIGH=${CLIP_HIGH:-0.28}
CLIP_C=${CLIP_C:-10.0}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1.0}
ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-1.0}
ROLLOUT_CONTEXT=${ROLLOUT_CONTEXT:-32768}
CONCURRENCY=${CONCURRENCY:-2560}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-320}
VLLM_MEM=${VLLM_MEM:-0.75}
TOKEN_BUDGET=${TOKEN_BUDGET:-98304}
NOGRAD_TOKEN_BUDGET=${NOGRAD_TOKEN_BUDGET:-262144}
ATTN_MEM_GIB=${ATTN_MEM_GIB:-85}
FA_LIBRARY=${FA_LIBRARY:-ck}
FREEZE_BLOCKS=${FREEZE_BLOCKS:-0}
VERIFY=${VERIFY:-0}
EVAL_BENCHMARKS=${EVAL_BENCHMARKS:-aime25,aime26}
WANDB_PROJECT=${WANDB_PROJECT:-granite-math-rl}
SEED=${SEED:-0}
EOF
fi
# shellcheck disable=SC1091
. "$RUN_DIR/config.env"
# The trainer rests at about 45 GiB per GPU (49 on one); vLLM needs VLLM_MEM of the 288 GiB free at start.
MEM_GATE=64

say() { echo "=== $(date -u +%FT%TZ) $* ==="; }
latest() { cat "$RUN_DIR/state/LATEST" 2>/dev/null || echo 0; }
alive() { [[ -n ${1:-} && -d /proc/$1 && $(cut -d' ' -f3 "/proc/$1/stat" 2>/dev/null) != Z ]]; }
max_used_gib() {  # largest per-GPU memory in use, GiB; 999 if rocm-smi gives nothing
  rocm-smi --showmeminfo vram 2>/dev/null | awk -F': ' '/Total Used Memory/ {v=$NF/2^30; n++; if (v>m) m=v} END {if (n) printf "%d\n", m; else print 999}'
}
wait_mem_below() {  # GiB, seconds
  local i
  for ((i = 0; i < $2; i += 5)); do (( $(max_used_gib) < $1 )) && return 0; sleep 5; done
  echo "GPU memory still above $1 GiB after $2 s (now $(max_used_gib))"; return 1
}
stop_server() { PORT=$PORT "$EVAL/scripts/serve_vllm.sh" stop >/dev/null 2>&1; }
trainer_pid() { cat "$RUN_DIR/trainer.pid" 2>/dev/null; }
is_our_trainer() { alive "$1" && tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null | grep -q -- "--run-dir $RUN_DIR "; }
kill_trainer() {
  local p; p=$(trainer_pid)
  is_our_trainer "$p" || return 0
  kill "$p"; local i=0; while alive "$p" && (( i < 24 )); do sleep 5; i=$((i + 1)); done
  alive "$p" && kill -9 "$p"
}
cleanup() { stop_server; kill_trainer; rm -rf "$SHM"; }
trap cleanup EXIT
trap 'exit 1' INT TERM

start_trainer() {
  rm -f "$SHM"/policy-*/READY "$RUN_DIR/FINISH"
  (
    cd "$G" || exit 1
    # shellcheck disable=SC1091
    . "$SFT/.venv/bin/activate"
    export HF_HOME=/mnt/shared/shuo/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
    # No expandable_segments: on this ROCm build empty_cache() then keeps the memory at the driver and
    # the rollout server cannot get it.
    unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
    if [[ -s /root/.wandb_key && -z ${NO_WANDB:-} ]]; then
      WANDB_API_KEY=$(cat /root/.wandb_key); export WANDB_API_KEY
      export WANDB_DISABLE_GIT=true WANDB_DISABLE_CODE=true WANDB_SILENT=true
    fi
    local verify=""
    [[ ${VERIFY:-0} == 1 ]] && verify="--verify"  # every gradient computed twice (about 2x the update time)
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 nohup python -m torch.distributed.run \
      --nproc_per_node=8 --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
      --local-ranks-filter 0 --role rank --tee 3 \
      "$G/trainer.py" --run-dir "$RUN_DIR" --shm-dir "$SHM" --init "$INIT" --assets "$INIT" \
      --total-steps "$TOTAL_STEPS" --save-every "$SAVE_EVERY" --eval-every "$EVAL_EVERY" \
      --lr "$LR" --clip-low "$CLIP_LOW" --clip-high "$CLIP_HIGH" --clip-c "${CLIP_C:-10.0}" --mb-prompts "$MB_PROMPTS" \
      --overlong "${OVERLONG:-wrong}" \
      --max-len "$ROLLOUT_CONTEXT" --token-budget "$TOKEN_BUDGET" --nograd-token-budget "$NOGRAD_TOKEN_BUDGET" \
      --attn-mem-gib "$ATTN_MEM_GIB" --fa-library "$FA_LIBRARY" --freeze-blocks "$FREEZE_BLOCKS" \
      --wandb-project "$WANDB_PROJECT" --run-name "$RUN_NAME" $verify ${TRAINER_ARGS:-} >>"$LOGS/trainer.log" 2>&1 9>&- &
    echo $! >"$RUN_DIR/trainer.pid"
  )
}

rollouts() {  # step
  # A config.env written before MIN_FRAC, MAX_WAVES, WAVE_MARGIN and OVERLONG existed keeps the rule it
  # ran with (accept from 75% of the target, three waves, no margin, cut answers counted as wrong).
  local k=$1 name=$RUN_NAME-p$1 rc
  wait_mem_below "$MEM_GATE" 300 || return 1
  NAME=$name PORT=$PORT MAX_MODEL_LEN=$ROLLOUT_CONTEXT REASONING_PARSER=deepseek_r1 LOG_DIR=$LOGS \
    "$EVAL/scripts/serve_vllm.sh" "$SHM/policy-$k" --gpu-memory-utilization "$VLLM_MEM" \
    --max-num-seqs "$MAX_NUM_SEQS" 9>&- || { stop_server; return 1; }
  # shellcheck disable=SC2086
  (cd "$EVAL" && .venv/bin/python "$G/rollout.py" --run-dir "$RUN_DIR" --step "$k" --pool "$POOL" \
    --model "$name" --base-url "http://127.0.0.1:$PORT/v1" --group-size "$GROUP_SIZE" \
    --target-groups "$TARGET_GROUPS" --max-groups "$MAX_GROUPS" --p-init "$P_INIT" \
    --min-frac "${MIN_FRAC:-0.75}" --max-waves "${MAX_WAVES:-3}" --wave-margin "${WAVE_MARGIN:-0}" \
    --overlong "${OVERLONG:-wrong}" \
    --temperature "$ROLLOUT_TEMPERATURE" --top-p "$ROLLOUT_TOP_P" --concurrency "$CONCURRENCY" \
    --seed "$SEED" ${ROLLOUT_ARGS:-}) >>"$LOGS/rollout.log" 2>&1
  rc=$?
  curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:num_preemptions_total/ {s+=$2} END {print "preemptions " s+0}' >>"$LOGS/rollout.log"
  stop_server
  wait_mem_below "$MEM_GATE" 300 || return 1
  return $rc
}

evaluate() {  # step
  [[ -n ${NO_EVAL:-} ]] && return 0
  grep -qs '"aime26/pass@1"' "$RUN_DIR/eval/step-$1/wandb_metrics.json" && return 0
  say "validating step $1"
  wait_mem_below 8 600 || return 1
  # eval_ckpt.sh refuses anything but the reference setting; keep stray settings out of its environment.
  env -u TEMPERATURE -u TOP_P -u MAX_TOKENS -u NUM_SAMPLES -u LIMIT -u TAG -u PORT \
    GPU=0,1,2,3,4,5,6,7 DP=8 MAX_MODEL_LEN=131072 CONCURRENCY=150 PARALLEL_BENCH=1 KEEP_HF=1 NO_WANDB=1 \
    BENCHMARKS="$EVAL_BENCHMARKS" WANDB_PROJECT="$WANDB_PROJECT" "$SFT/eval_ckpt.sh" "$RUN_DIR" "$1" 9>&-
}

# Validation results go into the training wandb run (rl_step = steps trained), not into a companion
# run. Only called while no trainer is alive: two writers on one wandb run lose rows.
log_evals() {
  [[ -s /root/.wandb_key && -z ${NO_WANDB:-} ]] || return 0
  "$SFT/.venv/bin/python" "$G/eval_wandb.py" "$RUN_DIR" "$RUN_NAME" "$WANDB_PROJECT" 9>&- \
    || say "validation results not logged to wandb"
}

fails=0
bail() { fails=$((fails + 1)); say "failure $fails: $1"; (( fails >= 3 )) && { say "giving up; needs a look"; exit 1; }; sleep 60; }

# A trainer left over from a driver that died would work on the same files.
kill_trainer
stop_server

while true; do
  [[ -f $RUN_DIR/STOP ]] && { say "STOP file present"; break; }
  N=$(latest)
  if (( N > 0 && (N % EVAL_EVERY == 0 || N >= TOTAL_STEPS) )); then
    evaluate "$N" || { bail "validation of step $N"; continue; }
  fi
  log_evals
  (( N >= TOTAL_STEPS )) && break

  # Rollouts of steps after the saved state were made by policies that no longer exist.
  for d in "$RUN_DIR"/rollouts/step-*; do
    [[ -d $d ]] || continue
    s=${d##*step-}
    if (( s > N )); then mv "$d" "$RUN_DIR/rollouts/stale-$(date -u +%Y%m%dT%H%M%S)-step-$s"; fi
  done
  rm -f "$RUN_DIR/rollouts/step-$N/GO" "$RUN_DIR/rollouts/step-$N/TRAIN_DONE"

  wait_mem_below 8 600 || { bail "GPUs busy before the trainer start"; continue; }
  say "trainer start at step $N"
  start_trainer
  pid=$(trainer_pid)
  k=$N; ok=1; stopping=0
  while (( k < TOTAL_STEPS )); do
    t0=$(date +%s)
    until [[ -f $SHM/policy-$k/READY ]]; do alive "$pid" || { ok=0; break; }; sleep 3; done
    (( ok )) || break
    tries=0
    until [[ -f $RUN_DIR/rollouts/step-$k/ROLLOUT_DONE ]]; do
      rollouts "$k" && continue
      tries=$((tries + 1)); say "rollout phase of step $k failed (try $tries)"
      alive "$pid" && (( tries < 3 )) || { ok=0; break; }
      sleep 30
    done
    (( ok )) || break
    wait_mem_below "$MEM_GATE" 300 || { ok=0; break; }   # the trainer needs the memory the server had
    t1=$(date +%s)
    touch "$RUN_DIR/rollouts/step-$k/GO"
    until [[ -f $RUN_DIR/rollouts/step-$k/TRAIN_DONE ]]; do alive "$pid" || { ok=0; break; }; sleep 3; done
    (( ok )) || break
    t2=$(date +%s)
    k=$((k + 1)); fails=0
    say "step $k done: rollouts $((t1 - t0)) s, training $((t2 - t1)) s"
    (( k % EVAL_EVERY == 0 || k >= TOTAL_STEPS )) && break   # the trainer saves and leaves by itself
    if [[ -f $RUN_DIR/STOP ]]; then touch "$RUN_DIR/FINISH"; stopping=1; break; fi
  done
  (( ok )) || { stop_server; bail "step $k (see $LOGS)"; }
  # Saving 44 GB can take a few minutes; after that the trainer has no reason to stay.
  i=0; while alive "$pid" && (( ok && i < 180 )); do sleep 5; i=$((i + 1)); done
  kill_trainer
  (( stopping )) && break
done
rm -rf "$SHM"
say "GRPO run ended at saved step $(latest)"
