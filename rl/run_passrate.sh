#!/bin/bash
# run_passrate.sh math|code <limit>   4 samples per problem with Qwen/Qwen3.5-9B under the eval's own preset
# for that model (eval/models.py: thinking on, temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5,
# 131072 context, no max_tokens). Resumable: same command again.
set -uo pipefail
export UV_CACHE_DIR=/mnt/shared/shuo/.cache/uv UV_LINK_MODE=copy HF_HOME=/mnt/shared/shuo/hf
E=/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning; O=/mnt/shared/shuo/rl/passrate
NAME=qwen3.5-9b; MODEL=Qwen/Qwen3.5-9B
case $1 in math) B=rl_math ;; code) B=rl_code ;; *) exit 1 ;; esac
export LOG_DIR=$O/logs; mkdir -p $LOG_DIR; cd $E
.venv/bin/python -m eval prepare --benchmarks lcb_v6 >/dev/null 2>&1
NAME=$NAME MAX_MODEL_LEN=131072 REASONING_PARSER=qwen3 scripts/serve_vllm.sh "$MODEL" --language-model-only || { echo "serve FAILED"; exit 1; }
date -u +"%FT%TZ start $1 limit $2"
.venv/bin/python /mnt/shared/shuo/rl/rl_eval.py run --benchmarks $B --model $NAME --run-name $NAME --output-root $O \
  --num-samples 4 --temperature 1.0 --top-p 0.95 --presence-penalty 1.5 \
  --extra-body '{"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": true}}' \
  --concurrency ${CONCURRENCY:-2400} --limit $2 > $LOG_DIR/$1_$2.log 2>&1
echo "exit $?"; date -u +"%FT%TZ end $1 limit $2"
scripts/serve_vllm.sh stop; sleep 15
echo "passrate $1 $2 finished"
