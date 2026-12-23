# Sourced by the shell scripts here. See paths.py for the meaning of the variables.
#   SFT_PYTHON       python with torch, torchtitan's requirements, transformers, pyarrow (default python3)
#   SFT_EVAL_PYTHON  python of the eval harness (default: its uv environment, post_train_eval/reasoning/.venv)
SFT_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SFT_CODE/../.." && pwd)
export SFT_WORK=${SFT_WORK:-$SFT_CODE/work}
export SFT_EVAL_DIR=${SFT_EVAL_DIR:-$REPO/post_train_eval/reasoning}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
SFT_PYTHON=${SFT_PYTHON:-python3}
SFT_EVAL_PYTHON=${SFT_EVAL_PYTHON:-$SFT_EVAL_DIR/.venv/bin/python}
SFT_LOGS=$SFT_WORK/logs
mkdir -p "$SFT_WORK" "$SFT_LOGS"
