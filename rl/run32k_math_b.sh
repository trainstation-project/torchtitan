#!/bin/bash
# Extension of the math filter: candidates 5000..7000 of math_order.jsonl, same server and settings.
set -uo pipefail
E=/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning; O=/mnt/shared/shuo/rl/passrate32k
cd $E
echo "$(date -u +%FT%TZ) start math_b"
.venv/bin/python /mnt/shared/shuo/rl/rl_eval.py run --benchmarks rl_math_b --model qwen3.5-9b --run-name qwen3.5-9b --output-root $O \
  --num-samples 4 --temperature 1.0 --top-p 0.95 --presence-penalty 1.5 \
  --extra-body '{"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": true}}' \
  --concurrency 2400 > $O/logs/rl_math_b.log 2>&1
echo "$(date -u +%FT%TZ) math_b exit $?"
