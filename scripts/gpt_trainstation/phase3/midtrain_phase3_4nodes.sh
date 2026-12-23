#!/usr/bin/env bash
# Phase 3 on the Phase 2 cluster: 4 nodes x 7 MI355X = 28 GPUs, midtrain_phase3.sh on every node. HSDP with one
# replica per node of a 7-way shard (shard groups stay inside a node: across nodes only GPUs of the same local rank
# share an RDMA rail), one 128K row per GPU and micro-batch, so a step of 56 rows is 2 micro-batches and the
# loader balances each step's two micro-batches (window 2). Checkpoints every 50 steps, latest 3 kept, written
# asynchronously.
#
# Usage, on every node, from a checkout on storage all nodes share:
#   NODE_RANK=<0..3> MASTER_ADDR=<node 0's address> CKPT=<Phase 2 final step folder> DATA=<mix folder> \
#   HIPKITTENS_LIB=... scripts/gpt_trainstation/phase3/midtrain_phase3_4nodes.sh \
#     --dump_folder <shared folder> --training.steps <steps of the mix> [extra trainer args]
# The same command resumes from the latest checkpoint in <dump_folder>/checkpoint (model, AdamW, LR schedule and
# the data loader's position). Cluster networking (RCCL over the Ionic NICs, GLOO_SOCKET_IFNAME, LD_LIBRARY_PATH)
# is set up by the caller, as /mnt/shared/ziming/launch-32gpu-tt/tt_run.sh does for Phases 1 and 2.

set -euo pipefail

NNODES=4 NGPU=7 exec "$(dirname "${BASH_SOURCE[0]}")/midtrain_phase3.sh" \
    --parallelism.data_parallel_replicate_degree 4 \
    --parallelism.data_parallel_shard_degree 7 \
    --checkpoint.no-load-only \
    --checkpoint.interval 50 \
    --checkpoint.keep-latest-k 3 \
    --checkpoint.async-mode async \
    --checkpoint.no-last-save-model-only \
    --comm.init_timeout_seconds 1800 \
    "$@"
