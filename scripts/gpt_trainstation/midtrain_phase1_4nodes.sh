#!/usr/bin/env bash
# Phase 1 as run on 4 nodes of 8x MI355X (W&B run p1-32gpu-2t-phase1-1220a): midtrain_phase1.sh on every node, HSDP
# with one replica per node of an 8-way shard, one 32K sample per micro-batch (7 per GPU and step) and no activation
# recomputation, full checkpoints every 50 steps (latest 3 kept) and a profile every 433 steps.
#
# Usage, on every node, from a checkout on storage all nodes share:
#   NODE_RANK=<0..3> MASTER_ADDR=<node 0's address> CKPT=... HIPKITTENS_LIB=... \
#     scripts/gpt_trainstation/midtrain_phase1_4nodes.sh --dump_folder <shared folder> [extra trainer args]
# The same command resumes from the latest checkpoint in <dump_folder>/checkpoint. Other environment as in
# midtrain_phase1.sh.

set -euo pipefail

NNODES=4 exec "$(dirname "${BASH_SOURCE[0]}")/midtrain_phase1.sh" \
    --parallelism.data_parallel_replicate_degree 4 \
    --parallelism.data_parallel_shard_degree 8 \
    --training.num_tokens_per_microbatch_per_dp_rank 32768 \
    --checkpoint.no-load-only \
    --checkpoint.interval 50 \
    --checkpoint.keep-latest-k 3 \
    --checkpoint.async-mode async \
    --checkpoint.no-last-save-model-only \
    --profiler.enable_profiling \
    --profiler.profile_freq 433 \
    --profiler.profiler_warmup 3 \
    --profiler.profiler_active 1 \
    --comm.init_timeout_seconds 1800 \
    "$@" \
    activation-checkpoint:none
