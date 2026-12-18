#!/bin/bash
# Pass-rate filter with Qwen/Qwen3.5-9B at a 32,768-token context (same as our training rows).
# Math and code clients share one server so the GPUs stay full. Resumable: run again.
set -uo pipefail
export UV_CACHE_DIR=/mnt/shared/shuo/.cache/uv UV_LINK_MODE=copy HF_HOME=/mnt/shared/shuo/hf
E=/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning; O=/mnt/shared/shuo/rl/passrate32k
export LOG_DIR=$O/logs; mkdir -p $LOG_DIR; cd $E
ML=${MATH_LIMIT:-5000}; CL=${CODE_LIMIT:-2000}
.venv/bin/python -m eval prepare --benchmarks lcb_v6 >/dev/null 2>&1
NAME=qwen3.5-9b MAX_MODEL_LEN=32768 REASONING_PARSER=qwen3 scripts/serve_vllm.sh Qwen/Qwen3.5-9B --language-model-only --max-num-seqs 320 || { echo "serve FAILED"; exit 1; }
client() {  # benchmark limit concurrency
  .venv/bin/python /mnt/shared/shuo/rl/rl_eval.py run --benchmarks $1 --model qwen3.5-9b --run-name qwen3.5-9b --output-root $O \
    --num-samples 4 --temperature 1.0 --top-p 0.95 --presence-penalty 1.5 \
    --extra-body '{"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": true}}' \
    --concurrency $3 --limit $2 > $LOG_DIR/$1_$2.log 2>&1
  echo "$(date -u +%FT%TZ) $1 $2 exit $?"
}
echo "$(date -u +%FT%TZ) start math $ML code $CL"
client rl_math $ML ${MATH_CONC:-1400} &
client rl_code $CL ${CODE_CONC:-600} &
wait
scripts/serve_vllm.sh stop; sleep 15; echo "run32k finished"
