#!/bin/bash
# IFEval and IFBench of HF-format checkpoints trained in the Granite 4.2 chat format, with the protocol of
# post_train_eval/instruction_following (thinking on, T 0.6, top-p 0.95, 5 samples, 32,768-token budget).
#
#   eval_if.sh <out dir> <name>:<hf dir> [<name>:<hf dir> ...]
#
# One model per GPU and benchmark (GPUs 0, 1, 2, ... in order), all at once; a benchmark that already has a
# summary.json is skipped. Start it from a plain shell of the image (its vLLM serves the models). N: samples.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SFT_ROOT=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
REPO=$(cd "$HERE/../.." && pwd); W=$SFT_ROOT/work
IFE=$REPO/post_train_eval/instruction_following
OUT=$1; shift
# A run with the file <run dir>/EVAL_ELSEWHERE is evaluated by an eval node (EVAL_WORKER=1), not by its driver.
if [[ -z ${EVAL_WORKER:-} && -f $(dirname "$OUT")/EVAL_ELSEWHERE ]]; then
  echo "evaluated elsewhere ($(dirname "$OUT")/EVAL_ELSEWHERE)"; exit 0
fi
mkdir -p "$OUT"
export NLTK_DATA=$W/nltk_data HF_HOME=$W/hf UV_CACHE_DIR=${SFT_SCRATCH:-/mnt/nvme/scratch/sft-repro}/uv
CFG=$IFE/configs/local_models.yaml
for m in "$@"; do  # (re)register the model under its name; other entries stay
  (flock 9; python3 -I - "$CFG" "${m%%:*}" "${m#*:}" <<'PY'
import os, re, sys
cfg, name, path = sys.argv[1:]
text = open(cfg).read() if os.path.exists(cfg) else ""
blocks = [b for b in re.split(r"(?m)^(?=\S)", text) if b.strip() and not b.startswith(name + ":")]
blocks.append(f'''{name}:
  local_path: {path}
  vllm_args: [--dtype, bfloat16, --max-model-len, "40960", --gpu-memory-utilization, "0.4",
              --attention-backend, ROCM_AITER_UNIFIED_ATTN,
              --reasoning-parser, granite_thinking_parser,
              --reasoning-parser-plugin, "${{PTE_PLUGIN_DIR}}/granite-4.2-3b@4e9c275e/granite_thinking_parser.py"]
  chat_template_kwargs: {{enable_thinking: true}}
  sampling: {{temperature: 0.6, top_p: 0.95}}
''')
open(cfg + ".tmp", "w").write("".join(blocks)); os.replace(cfg + ".tmp", cfg)
PY
  ) 9> "$CFG.lock"
done
gpu=0; pids=()
for m in "$@"; do
  for bench in ifeval ifbench; do
    ls "$OUT/${m%%:*}/$bench"/*/summary.json > /dev/null 2>&1 || {
      bash "${RUN_BENCH:-$IFE/scripts/run_bench.sh}" "${m%%:*}" "$bench" "$gpu" "$OUT" > "$OUT/${m%%:*}.$bench.log" 2>&1 & pids+=($!); }
    gpu=$((gpu + 1))
  done
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for m in "$@"; do
  for f in "$OUT/${m%%:*}"/*/*/summary.json; do
    [[ -f $f ]] && echo "$f: $(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1]))["metrics"]; print({k: round(100 * (v["mean"] if isinstance(v, dict) else v), 2) for k, v in m.items() if k in ("prompt_strict", "prompt_loose")})' "$f")"
  done
done
exit $rc
