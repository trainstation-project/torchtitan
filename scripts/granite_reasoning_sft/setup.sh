#!/usr/bin/env bash
# One-time setup of the working directory: base model files, eval harness, leak-gate rules.
set -euo pipefail
. "$(dirname "$0")/env.sh"

# 1. Base model: links to the hub snapshot plus the training chat template (the base model has none).
A=$SFT_WORK/assets/granite-4.1-3b-base
mkdir -p "$A"
SNAP=$("$SFT_PYTHON" -c 'from huggingface_hub import snapshot_download
print(snapshot_download("ibm-granite/granite-4.1-3b-base"))')
for f in config.json generation_config.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
    model.safetensors.index.json special_tokens_map.json tokenizer.json tokenizer_config.json; do
  ln -sfn "$SNAP/$f" "$A/$f"
done
rm -f "$A/chat_template.jinja" && cp "$SFT_CODE/chat_template.jinja" "$A/chat_template.jinja"

# 2. Eval harness: its own environment, the benchmark data and the code sandbox.
(cd "$SFT_EVAL_DIR" && uv sync && uv run python -m eval prepare)

# 3. Data gate of K2 Horizon (Apache 2.0), used by analysis/leak_scan.py.
P=$SFT_WORK/ext/process_entry
if [[ ! -d $P ]]; then
  git clone https://github.com/ifm-ai/process_entry "$P" && git -C "$P" checkout 4aabc78
fi
echo "setup done: $SFT_WORK"
