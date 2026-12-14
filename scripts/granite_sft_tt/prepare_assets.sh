#!/bin/bash
# Once: starting checkpoints and data of the recipes, under $SFT_ROOT/work, every file pinned by revision and
# checked by sha256. Uses the image's python3 (huggingface_hub) and curl.
#   IF:         models/granite-4.1-3b-base-chatml (scripts/skyrl/make_model_dir.sh) and the pretokenized data
#   math, code: assets/granite-4.1-3b-base (scripts/granite_reasoning_sft/setup.sh, step 1) and the prepared sets
set -euo pipefail
R=${SFT_ROOT:?set SFT_ROOT}; T=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); W=$R/work
mkdir -p "$W/models" "$W/assets" "$W/data"
export HF_HOME=$W/hf HF_HUB_DISABLE_PROGRESS_BARS=1

M=$W/models/granite-4.1-3b-base-chatml
[ -f "$M/SHA256SUMS" ] || bash "$T/scripts/skyrl/make_model_dir.sh" "$M" > "$W/models/make_model_dir.log" 2>&1
echo "IF model dir: $(sha256sum "$M/SHA256SUMS" | cut -d" " -f1) (expected 9427a53d0616b7671f2f3b430cb9235f33105fa8331db44eceb7d3d382cb0cd5)"

A=$W/assets/granite-4.1-3b-base
mkdir -p "$A"
for f in config.json generation_config.json special_tokens_map.json tokenizer.json tokenizer_config.json; do
  [ -s "$A/$f" ] || curl -fsSL --retry 5 -o "$A/$f" "https://huggingface.co/ibm-granite/granite-4.1-3b-base/resolve/dacb9cb9157bec98e99b09f285c92a4d58405c96/$f"
done
for f in model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json; do ln -sfn "$M/$f" "$A/$f"; done
cp "$T/scripts/granite_reasoning_sft/chat_template.jinja" "$A/chat_template.jinja"

for d in math:shuo-yuan/granite-sft-math-speciale-k4:8be7589b0319cd04b9e564782af123509a9e3d47:data_math_speciale_k4_v1 \
         code:shuo-yuan/granite-sft-code-pool4:cc0423e3d7deb88b72906f0bb0dc861596bdc4fa:data_code_pool4_aligned_v2; do
  IFS=: read -r name repo rev dir <<<"$d"
  [ -f "$W/$dir/train-00000.parquet" ] || python3 -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", revision=sys.argv[2], local_dir=sys.argv[3])' "$repo" "$rev" "$W/$dir" > "$W/data/download_$name.log" 2>&1
  echo "$name data: $(ls "$W/$dir" | wc -l) files, $(du -sh "$W/$dir" | cut -f1)"
done

# The IF data of scripts/skyrl/sft_if_data.md (private dataset: needs an HF token that can read trainstation-project).
# SFT_IF_SRC: a local copy of its pretokenized/ folder to use instead of downloading.
I=$W/data/if-sft-v2/pretokenized
mkdir -p "$I"
if [ ! -s "$I/data.parquet" ] || [ ! -s "$I/holdout_control.parquet" ]; then
  if [ -n "${SFT_IF_SRC:-}" ]; then cp "$SFT_IF_SRC"/data.parquet "$SFT_IF_SRC"/holdout_control.parquet "$I"/
  else python3 -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download("trainstation-project/if-sft-v2", repo_type="dataset", revision="db3d5cc8f6b884a8c36a2622ea78ddf3bfbf7191", allow_patterns=["pretokenized/*"], local_dir=sys.argv[1])' "$W/data/if-sft-v2" > "$W/data/download_if.log" 2>&1
  fi
fi
(cd "$I" && sha256sum -c - <<SUMS
cf644cc89811ad2691f5ff9d4a657f36145598b36beef3d30be1aaf5d065138e  data.parquet
c0f88c9799ca1f412b0236f1cf03887290499954ef7e96975aa67610b2dca8ee  holdout_control.parquet
SUMS
)
# The math and code files our runs trained on.
(cd "$W" && sha256sum -c --quiet "$T/scripts/granite_sft_tt/env/data.sha256") && echo "math and code data match env/data.sha256"
echo "assets ready under $W"
