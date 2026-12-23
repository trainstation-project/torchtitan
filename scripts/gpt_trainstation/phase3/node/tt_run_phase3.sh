#!/bin/bash
# One node's share of the real Phase 3 run on the Phase 2 cluster (4 holder pods x 7 MI355X), started in each
# holder pod with kubectl exec, like /mnt/shared/ziming/launch-32gpu-tt/tt_run.sh starts Phases 1 and 2. Same
# environment as tt_run.sh (venv, Ionic RDMA libraries, Gloo interface, HipKittens, W&B main-runs); the trainer
# command is midtrain_phase3_4nodes.sh (SFT data loader, window 2, checkpoints every 50 steps, keep 3).
#   env: RUN (outputs in /mnt/shared/charlie/phase3/runs/$RUN), MASTER (node 0 host IP), PORT, CODE (checkout of
#        the Phase 3 branch on shared storage), CKPT (Phase 2's final full step folder), DATA (mix folder),
#        STEPS (required: the mix's step count), WANDB_ID (W&B on when set), WANDB_GROUP (default phase3),
#        EXTRA (extra trainer args)
# The node rank is the holder pod's JOB_COMPLETION_INDEX. A relaunch with the same RUN resumes from the newest
# checkpoint (model, AdamW, LR schedule, data loader).
set -uo pipefail
: "${RUN:?}" "${MASTER:?}" "${PORT:?}" "${CODE:?}" "${CKPT:?}" "${DATA:?}" "${STEPS:?}"
export NODE_RANK=${JOB_COMPLETION_INDEX:?not in a holder pod} MASTER_ADDR=$MASTER MASTER_PORT=$PORT
OUT=/mnt/shared/charlie/phase3/runs/$RUN
mkdir -p "$OUT/logs"
exec >> "$OUT/logs/node$NODE_RANK.log" 2>&1
say() { echo "[tt_run_phase3 $(date -u +%FT%TZ) node=$NODE_RANK host=$(hostname)] $*"; }
[ -e /tmp/holder-ready ] || say "WARNING: holder setup not finished (/tmp/holder-ready missing)"
echo $$ > "$OUT/logs/node$NODE_RANK.pid"
source /mnt/shared/ziming/venv/bin/activate
export PATH="$(dirname "$(command -v ninja)"):$PATH"
export LD_LIBRARY_PATH=/opt/ionic-real:/mnt/shared/ziming/tools/hk-libs:/mnt/shared/ziming/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib
export HIPKITTENS_LIB=/mnt/shared/ziming/tools/hk-libs/primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET LOG_RANK=0
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-ens3}
export PYTHONDONTWRITEBYTECODE=1 CKPT DATA
WANDB_ARGS=()
if [ -n "${WANDB_ID:-}" ]; then
  export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_TEAM=trainstation-team WANDB_PROJECT=main-runs
  export WANDB_RESUME=allow WANDB_RUN_GROUP=${WANDB_GROUP:-phase3} WANDB_RUN_ID=$WANDB_ID WANDB_RUN_NAME=${WANDB_NAME:-$RUN}
  export WANDB_API_KEY="$(tr -d '[:space:]' < /mnt/shared/ziming/wandb_key)"   # never printed
  WANDB_ARGS=(--metrics.enable-wandb)
fi
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
say "run=$RUN master=$MASTER:$PORT code=$CODE ckpt=$CKPT data=$DATA steps=$STEPS wandb=${WANDB_ID:-off} extra=${EXTRA:-}"
bash "$CODE/scripts/gpt_trainstation/phase3/midtrain_phase3_4nodes.sh" --dump_folder "$OUT/dump" \
  --training.steps "$STEPS" "${WANDB_ARGS[@]}" "${EXTRA_ARGS[@]}"
rc=$?
say "exit $rc"; echo $rc > "$OUT/logs/node$NODE_RANK.rc"
exit $rc
