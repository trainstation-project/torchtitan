#!/usr/bin/env bash
# Start the image's vLLM (vllm-openai-rocm) in the background and wait until it is healthy.
#
#   scripts/serve_vllm.sh /path/to/model [extra vllm args...]
#   scripts/serve_vllm.sh stop
#
# Env knobs: NAME (served model name), TP, DP (TP*DP <= 8 GPUs), PORT, MAX_MODEL_LEN,
# REASONING_PARSER (set to "" for models without a thinking block), LOG_DIR (default:
# $EVAL_LOGS, else logs/ next to this package).
# Binds to 127.0.0.1 only; use `kubectl port-forward` to reach it from a laptop.
set -euo pipefail

PORT=${PORT:-8000}
LOG_DIR=${LOG_DIR:-${EVAL_LOGS:-$(cd "$(dirname "$0")/.." && pwd)/logs}}
PID_FILE=/tmp/vllm_${PORT}.pid

if [[ "${1:-}" == "stop" ]]; then
  [[ -f $PID_FILE ]] && kill "$(cat "$PID_FILE")" && rm -f "$PID_FILE" && echo "stopped"
  exit 0
fi

MODEL=${1:?usage: serve_vllm.sh /path/to/model [extra vllm args...]}
shift
NAME=${NAME:-$(basename "$MODEL")}
TP=${TP:-1}
DP=${DP:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
REASONING_PARSER=${REASONING_PARSER-qwen3}

if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
  echo "a server is already healthy on port ${PORT}:"
  curl -s "http://127.0.0.1:${PORT}/v1/models" | head -c 300; echo
  exit 0
fi

mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/vllm_${NAME}_$(date -u +%Y%m%d_%H%M%S).log
ln -sfn "$LOG" "$LOG_DIR/vllm_latest.log"

# --generation-config vllm: ignore the model's generation_config.json so that the
# sampling parameters are exactly the ones the eval client sends.
ARGS=(serve "$MODEL" --served-model-name "$NAME"
  --tensor-parallel-size "$TP" --data-parallel-size "$DP"
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90
  --generation-config vllm --enable-prefix-caching
  --host 127.0.0.1 --port "$PORT")
[[ -n "$REASONING_PARSER" ]] && ARGS+=(--reasoning-parser "$REASONING_PARSER")

# Use the system vllm from the image, not whatever venv is active.
nohup /usr/bin/env -u VIRTUAL_ENV PATH="/usr/local/bin:/usr/bin:/bin:$PATH" \
  vllm "${ARGS[@]}" "$@" >"$LOG" 2>&1 &
echo $! >"$PID_FILE"
echo "vllm pid $(cat "$PID_FILE"), log: $LOG"

for _ in $(seq 1 360); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    echo "ready: http://127.0.0.1:${PORT}/v1 (model name: ${NAME})"
    exit 0
  fi
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "vllm exited; last log lines:" >&2
    tail -n 30 "$LOG" >&2
    exit 1
  fi
  sleep 5
done
echo "timed out waiting for vllm; see $LOG" >&2
exit 1
