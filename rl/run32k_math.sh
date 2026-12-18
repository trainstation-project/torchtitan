#!/bin/bash
# Math-only pass-rate filter with Qwen/Qwen3.5-9B at a 32,768-token context. Resumable: run again.
set -uo pipefail
export UV_CACHE_DIR=/mnt/shared/shuo/.cache/uv UV_LINK_MODE=copy HF_HOME=/mnt/shared/shuo/hf
E=/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning; O=/mnt/shared/shuo/rl/passrate32k
export LOG_DIR=$O/logs; mkdir -p $LOG_DIR; cd $E
ML=${MATH_LIMIT:-5000}
NAME=qwen3.5-9b MAX_MODEL_LEN=32768 REASONING_PARSER=qwen3 scripts/serve_vllm.sh Qwen/Qwen3.5-9B --language-model-only --max-num-seqs 320 || { echo "serve FAILED"; exit 1; }
echo "$(date -u +%FT%TZ) start math $ML"
.venv/bin/python /mnt/shared/shuo/rl/rl_eval.py run --benchmarks rl_math --model qwen3.5-9b --run-name qwen3.5-9b --output-root $O \
  --num-samples 4 --temperature 1.0 --top-p 0.95 --presence-penalty 1.5 \
  --extra-body '{"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": true}}' \
  --concurrency ${MATH_CONC:-2400} --limit $ML > $LOG_DIR/rl_math_$ML.log 2>&1
echo "$(date -u +%FT%TZ) math $ML exit $?"
scripts/serve_vllm.sh stop; sleep 15; echo "math32k finished"
