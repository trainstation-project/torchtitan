#!/usr/bin/env bash
# Run one benchmark for one model on one GPU with the protocol behind README.md's numbers:
#   1. start a fresh vLLM server (`pte serve-cmd`, prefix caching off) and wait for /health;
#   2. `pte gen` into a new run dir, then stop the server;
#   3. garble gate (scripts/garble_check.py): a failing attempt's run dir is moved aside and the benchmark is
#      regenerated on a fresh server, up to 3 attempts; an attempt is accepted if it passes or its rate repeats;
#   4. `pte score` -> RUN_DIR/summary.json.
#
#   bash scripts/run_bench.sh MODEL_KEY BENCH [GPU] [OUT_DIR]      e.g. bash scripts/run_bench.sh qwen3.5-4b ifeval 0 runs
#
# Env: N (samples per prompt, default 5), PORT (default 8000 + GPU), HEALTH_TIMEOUT_S (default 1800),
#      GPU_ENV (default HIP_VISIBLE_DEVICES if amd-smi is on PATH, else CUDA_VISIBLE_DEVICES).
set -euo pipefail
MODEL=${1:?usage: run_bench.sh MODEL_KEY BENCH [GPU] [OUT_DIR]}
BENCH=${2:?usage: run_bench.sh MODEL_KEY BENCH [GPU] [OUT_DIR]}
GPU=${3:-0}
OUT=${4:-runs}
: "${N:=5}" "${PORT:=$((8000 + GPU))}" "${HEALTH_TIMEOUT_S:=1800}"
if [[ -z "${GPU_ENV:-}" ]]; then
    if command -v amd-smi > /dev/null; then GPU_ENV=HIP_VISIBLE_DEVICES; else GPU_ENV=CUDA_VISIBLE_DEVICES; fi
fi
mkdir -p "$OUT/logs"
OUT=$(cd "$OUT" && pwd)
cd "$(dirname "$0")/.."
LOG="$OUT/logs/$MODEL.$BENCH"

GEN=(uv run pte gen --model "$MODEL" --bench "$BENCH" --n "$N" --out "$OUT" --port "$PORT")
RUN=$("${GEN[@]}" --print-run-dir)
if [[ -e $RUN ]]; then
    echo "$RUN exists; move it aside first (every run gets its own fresh server)"
    exit 1
fi
SERVE=$(uv run pte serve-cmd --model "$MODEL" --port "$PORT")
read -ra SERVE_ARGV <<< "$SERVE"

port_open() { (exec 3<> "/dev/tcp/127.0.0.1/$PORT") 2> /dev/null; }
SERVER_PID=""
stop() {
    [[ -n $SERVER_PID ]] || return 0
    kill "$SERVER_PID" 2> /dev/null || true
    wait "$SERVER_PID" 2> /dev/null || true
    SERVER_PID=""
    local deadline=$((SECONDS + 300))
    while port_open; do
        if ((SECONDS > deadline)); then echo "port $PORT still open 300s after the server exited"; exit 1; fi
        sleep 2
    done
}
trap stop EXIT

PREV_PCT=""
for attempt in 1 2 3; do
    if curl -sf "localhost:$PORT/health" > /dev/null; then
        echo "a server already answers on port $PORT; stop it or set PORT"
        exit 1
    fi
    SERVE_LOG="$LOG.attempt$attempt.serve.log"
    echo "$(date -Is) attempt $attempt, serve: $SERVE" | tee "$SERVE_LOG"
    env "$GPU_ENV=$GPU" "${SERVE_ARGV[@]}" >> "$SERVE_LOG" 2>&1 &
    SERVER_PID=$!
    deadline=$((SECONDS + HEALTH_TIMEOUT_S))
    until curl -sf "localhost:$PORT/health" > /dev/null; do
        if ! kill -0 "$SERVER_PID" 2> /dev/null; then echo "server exited, see $SERVE_LOG"; exit 1; fi
        if ((SECONDS > deadline)); then echo "server not healthy after ${HEALTH_TIMEOUT_S}s, see $SERVE_LOG"; exit 1; fi
        sleep 10
    done

    "${GEN[@]}" --serve-cmd "$SERVE" 2>&1 | tee "$LOG.attempt$attempt.gen.log"
    stop
    mv "$SERVE_LOG" "$RUN/server.log"

    if GATE=$(uv run python scripts/garble_check.py "$RUN" ${PREV_PCT:+--prev-pct "$PREV_PCT"}); then
        echo "$GATE" | tee -a "$LOG.gate.log"
        break
    fi
    echo "$GATE" | tee -a "$LOG.gate.log"
    [[ $GATE =~ =\ ([0-9.]+)% ]]
    PREV_PCT=${BASH_REMATCH[1]}
    mv "$RUN" "${RUN}_attempt${attempt}_corrupt${PREV_PCT}pct"
    echo "moved the failing run dir to ${RUN}_attempt${attempt}_corrupt${PREV_PCT}pct"
    if ((attempt == 3)); then
        echo "garble gate failed on 3 fresh servers; not scored"
        exit 3
    fi
done

uv run pte score --run "$RUN" | tee "$LOG.score.log"
echo "$(date -Is) done: $RUN/summary.json"
