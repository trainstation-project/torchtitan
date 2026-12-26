#!/bin/bash
# Does the SGLang ROCm image (built for MI300X) serve an exported checkpoint
# on an MI210? Starts the server, sends one request, stops.
#SBATCH -J sglang-smoke
#SBATCH -o %x.%j.out
#SBATCH -p devel
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:20:00
set -uo pipefail
SIF="$WORK/containers/sglang-v1.0.1-rocm10-mi30x.sif"
MODEL="$WORK/runs/${RUN:-3p5b-6t-2.0T-lce-phase1}/hf"
export HF_HOME="$WORK/hf_cache"
apptainer exec --rocm --bind /work1 "$SIF" python3 -m sglang.launch_server \
    --model-path "$MODEL" --trust-remote-code --host 127.0.0.1 --port 30000 \
    --context-length 32768 ${EXTRA:-} > "$TMPDIR/server.log" 2>&1 &
pid=$!
for i in $(seq 1 90); do
    curl -sf http://127.0.0.1:30000/health > /dev/null && { echo "server up after $((i*10))s"; break; }
    kill -0 $pid 2>/dev/null || { echo "server exited"; break; }
    sleep 10
done
curl -s http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
    -d '{"text": "The capital of France is", "sampling_params": {"max_new_tokens": 16, "temperature": 0}}' | cut -c1-600
echo; echo "--- server log tail"; grep -av "^\s*$" "$TMPDIR/server.log" | tail -25 | cut -c1-300
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo "done $(date -Is)"
