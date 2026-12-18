#!/bin/bash
# Overlap the code pilot's tail with the math run so the GPUs stay full. Server is the one already up.
set -uo pipefail
E=/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning; O=/mnt/shared/shuo/rl/passrate; L=$O/logs
cd $E
until [ "$(wc -l < $O/qwen3.5-9b/rl_code/samples.jsonl)" -ge 2160 ]; do sleep 30; done
echo "$(date -u +%FT%TZ) start math limit ${MATH_LIMIT:-5000}"
.venv/bin/python /mnt/shared/shuo/rl/rl_eval.py run --benchmarks rl_math --model qwen3.5-9b --run-name qwen3.5-9b --output-root $O \
  --num-samples 4 --temperature 1.0 --top-p 0.95 --presence-penalty 1.5 \
  --extra-body '{"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": true}}' \
  --concurrency 800 --limit ${MATH_LIMIT:-5000} > $L/math_${MATH_LIMIT:-5000}.log 2>&1
echo "$(date -u +%FT%TZ) math client exit $?"
