#!/bin/bash
cd /mnt/shared/shuo/rl/grpo/rl9 || exit 1
nohup bash join.sh >>join.log 2>&1 </dev/null &
echo "RL9 worker pid $!"
