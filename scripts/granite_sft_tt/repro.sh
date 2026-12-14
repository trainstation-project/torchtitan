#!/bin/bash
# Reproduce the SFT runs of ibm-granite/granite-4.1-3b-base on torchtitan's native Granite model, with the
# commands, data, starting checkpoints and settings we ran them with (README.md has the details and our
# numbers). One run uses all 8 GPUs of one MI355X node.
#
#   export SFT_ROOT=/mnt/shared/$USER/sft-repro     # persistent: runs, logs, data, the Python environment
#   repro.sh setup      once: Python environment, starting checkpoints, data, eval harnesses
#   repro.sh math       4,800 steps, AIME 2025/2026 at steps 1,600 / 3,200 / 4,800      (run math-tt)
#   repro.sh code       4,800 steps, LiveCodeBench v6 at steps 1,600 / 3,200 / 4,800    (run code-tt)
#   repro.sh if         seed 401, 19,384 steps, then IFEval and IFBench                 (run if-s401)
#   repro.sh mix-data   once, before mix: math and code re-rendered in the Granite 4.2 chat format
#   repro.sh mix        math + code + IF in one run: 10,582 steps, all five benchmarks at steps
#                       2,000 / 4,000 / 6,000 / 8,000 / 10,582                          (run mix-tt)
#   repro.sh if-mixrecipe   control: IF alone under the mix recipe, 982 steps, IFEval and IFBench
#   repro.sh results    the scores found under $SFT_ROOT/runs
#
# A run is resumable: after a crash or a node preemption the same command continues from the newest
# checkpoint. Run it under nohup (or as an item of queue.sh); its log is $SFT_ROOT/logs/<run>.drive.log.
# Start it from a plain shell of the image: the evals serve the model with the image's vLLM (0.33.0).
#
# Env: WANDB=1 logs training to W&B (WANDB_API_KEY, or SFT_KEYS_FILE: a file that sets it).
#      FAST=0 trains math and code with stock attention instead of HipKittens (our runs: FAST=1; the stock
#      path is slower and needs no extra library).
#      NO_EVAL=1 trains and exports only.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
export SFT_ROOT=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
W=$SFT_ROOT/work
mkdir -p "$SFT_ROOT/logs"

need_hipkittens() {  # the attention library of the fast path; env.sh says where it is expected
  [[ ${FAST:-1} == 1 ]] || return 0
  local lib
  lib=$(. "$HERE/env.sh" && echo "$HIPKITTENS_LIB")
  [[ -f $lib ]] || { echo "HIPKITTENS_LIB=$lib is missing: build it (build_hipkittens.sh, see README.md) or set FAST=0"; exit 1; }
}

second_samples() {  # <run> <benchmarks>: samples 5-9 of the final step; with samples 0-4 that is 10 per problem
  [[ -n ${NO_EVAL:-} ]] && return 0
  SFT_WORK=$W SFT_EVAL_DIR=$REPO/post_train_eval/reasoning HF_HOME=$W/hf WANDB_KEY_FILE=/nonexistent \
    GPU=0,1,2,3,4,5,6,7 DP=8 CONCURRENCY=150 PARALLEL_BENCH=1 KEEP_HF=1 BENCHMARKS=$2 TAG=_seed5 SEED=5 \
    bash "$REPO/scripts/granite_reasoning_sft/eval_ckpt.sh" "$SFT_ROOT/runs/$1" 4800 \
    >> "$SFT_ROOT/logs/eval-$1-step-4800_seed5.log" 2>&1
}

case ${1:-} in
  setup)
    # 1. The trainer's environment (torch 2.16.0.dev20261109+rocm10.0, env/requirements.lock.txt).
    TT_VENV=${TT_VENV:-$SFT_ROOT/venvs/tt216}
    [[ -x $TT_VENV/bin/python ]] || bash "$HERE/env/setup_env.sh" "$TT_VENV"
    # 2. Starting checkpoints and data, pinned by revision and sha256.
    bash "$HERE/prepare_assets.sh"
    # 3. Reasoning eval harness (AIME, LiveCodeBench): its uv environment, the benchmark data, the code sandbox.
    (cd "$REPO/post_train_eval/reasoning" && uv sync && HF_HOME=$W/hf .venv/bin/python -m eval prepare --benchmarks aime25,aime26,lcb_v6)
    # 4. IF eval harness (IFEval, IFBench): its uv environment, the upstream scorers, NLTK data, the parser plugin.
    (
      cd "$REPO/post_train_eval/instruction_following"
      export NLTK_DATA=$W/nltk_data
      uv sync
      uv run python scripts/fetch_vendor.py
      uv run python -m nltk.downloader -d "$NLTK_DATA" punkt_tab punkt stopwords averaged_perceptron_tagger_eng
      uv run python scripts/check_scorers.py
      curl -fsSL --create-dirs -o plugins/granite-4.2-3b@4e9c275e/granite_thinking_parser.py \
        https://huggingface.co/ibm-granite/granite-4.2-3b/resolve/4e9c275e232f10211ec88644d106a1f6a1b60e06/granite_thinking_parser.py
    )
    echo "setup done. The fast attention path (math, code) also needs the HipKittens library: see README.md."
    ;;
  math)
    need_hipkittens
    DOMAIN=math RUN=${RUN:-math-tt} TOTAL=4800 EVERY=1600 bash "$HERE/drive_reasoning.sh" >> "$SFT_ROOT/logs/${RUN:-math-tt}.drive.log" 2>&1
    second_samples "${RUN:-math-tt}" aime25,aime26
    ;;
  code)
    need_hipkittens
    DOMAIN=code RUN=${RUN:-code-tt} TOTAL=4800 EVERY=1600 bash "$HERE/drive_reasoning.sh" >> "$SFT_ROOT/logs/${RUN:-code-tt}.drive.log" 2>&1
    second_samples "${RUN:-code-tt}" lcb_v6
    ;;
  if)
    # drive_if.sh trains with stock attention (the documents are short). The run is $NAME-s<seed>.
    SEEDS=${SEEDS:-401} NAME=${NAME:-if} bash "$HERE/drive_if.sh" >> "$SFT_ROOT/logs/${NAME:-if}.drive.log" 2>&1
    ;;
  mix-data)
    # One pretokenized file per input file, rendered like the IF data (render42.py); rows over 32,768 tokens
    # are dropped. The result is checked against the files our run trained on.
    for d in math:data_math_speciale_k4_v1 code:data_code_pool4_aligned_v2; do
      [[ -f $W/data42/${d%%:*}/stats.json ]] && continue
      (. "$HERE/env.sh" && ROCR_VISIBLE_DEVICES= python "$HERE/build_render42.py" \
        "$W/models/granite-4.1-3b-base-chatml" "$W/${d#*:}" "$W/data42/${d%%:*}")
    done
    (cd "$W" && sha256sum -c --quiet "$HERE/env/data42.sha256") && echo "data42 matches env/data42.sha256"
    ;;
  mix)
    need_hipkittens
    [[ -f $W/data42/math/stats.json && -f $W/data42/code/stats.json ]] || { echo "run first: repro.sh mix-data"; exit 1; }
    RUN=${RUN:-mix-tt} EVERY=${EVERY:-2000} EVAL_STEPS=${EVAL_STEPS:-"2000 4000 6000 8000 10582"} \
      bash "$HERE/drive_mix.sh" >> "$SFT_ROOT/logs/${RUN:-mix-tt}.drive.log" 2>&1
    ;;
  if-mixrecipe)
    need_hipkittens
    [[ -f $W/data42/math/stats.json && -f $W/data42/code/stats.json ]] || { echo "run first: repro.sh mix-data"; exit 1; }
    RUN=${RUN:-if-mixrecipe}
    SFT_MIX_DOMAINS=if RUN=$RUN NO_EVAL=1 bash "$HERE/drive_mix.sh" >> "$SFT_ROOT/logs/$RUN.drive.log" 2>&1
    bash "$HERE/eval_if.sh" "$SFT_ROOT/runs/$RUN/eval-if" "$RUN-step-982:$SFT_ROOT/runs/$RUN/hf/step-982" \
      >> "$SFT_ROOT/logs/eval-$RUN-step-982.if.log" 2>&1
    ;;
  results)
    python3 -I - "$SFT_ROOT/runs" <<'PY'
import glob, json, os, sys

root = sys.argv[1]
for f in sorted(glob.glob(f"{root}/*/eval/step-*/wandb_metrics.json")):
    m = json.load(open(f))
    print(os.path.relpath(os.path.dirname(f), root), {k: round(v, 2) for k, v in m.items() if k.endswith("pass@1")})
for f in sorted(glob.glob(f"{root}/*/*/*/*/summary.json") + glob.glob(f"{root}/*/eval-if/*/*/*/summary.json")):
    j = json.load(open(f))
    m = j.get("metrics")
    if not isinstance(m, dict) or "prompt_strict" not in m:
        continue
    val = {k: round(100 * (v["mean"] if isinstance(v, dict) else v), 2) for k, v in m.items() if k in ("prompt_strict", "prompt_loose")}
    print(os.path.relpath(os.path.dirname(f), root), val)
PY
    ;;
  *)
    sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
