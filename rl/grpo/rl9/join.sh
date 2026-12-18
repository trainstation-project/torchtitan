#!/bin/bash
set -euo pipefail
cd /mnt/shared/shuo/rl/grpo/rl9
if [[ $(hostname) == shuo-dev-7cc9f74455-tgfbt ]]; then echo "Use the second node"; exit 1; fi
exec 8>remote.lock
flock -n 8 || { echo 'Worker already active'; exit 1; }
echo "RL9 remote $(hostname) $(date -u)" 
echo "RL9 remote $(hostname) $(date -u)" >>remote.log
while true; do
  { hostname; date -u +%s; python3 -c 'import importlib.metadata as m; print(m.version("vllm"))'; rocm-smi --showmeminfo vram; } >remote.tmp
  mv remote.tmp remote.info
  if [[ -f enable.remote && -f node.py ]]; then
    exec python3 -u node.py remote >>remote.log 2>&1
  fi
  sleep 10
done
