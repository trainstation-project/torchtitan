# Phase 3 prep environment on an MI355X node (source this). The venv is used through PATH, as in sft-repro.
unset LD_LIBRARY_PATH ROCM_PATH HIP_PATH HIP_DEVICE_LIB_PATH HIP_CLANG_PATH PYTHONPATH VIRTUAL_ENV
export P3=${P3:-/mnt/shared/charlie/phase3}
export TT=${TT:-$P3/torchtitan}
export TT_VENV=${TT_VENV:-/mnt/shared/charlie/venvs/tt216}
export PY=$TT_VENV/bin/python
export PATH=$TT_VENV/bin:$PATH
_sp=$TT_VENV/lib/python3.12/site-packages
_ld=
for _d in "$_sp"/_rocm_sdk_core/lib "$_sp"/_rocm_sdk_core/lib/rocm_sysdeps/lib \
          "$_sp"/_rocm_sdk_libraries*/lib "$_sp"/_rocm_sdk_libraries*/lib/rocm_sysdeps/lib "$_sp"/torch/lib; do
  [ -d "$_d" ] && _ld=$_ld${_ld:+:}$_d
done
export LD_LIBRARY_PATH=$_ld
if [ -d "$_sp/torch/lib/hipblaslt/library" ]; then export HIPBLASLT_TENSILE_LIBPATH=$_sp/torch/lib/hipblaslt/library; fi
unset _sp _ld _d
export PYTHONPATH=$TT
export TOKENIZER=${TOKENIZER:-$P3/tokenizer/kimi-k3-d1-qwen4}
export HIPKITTENS_LIB=${HIPKITTENS_LIB:-/mnt/shared/charlie/sft-repro/lib/pt_ext/primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so}
export CKPT_PHASE1=/mnt/shared/ziming/runs/phase1-4node/p1-32gpu-2t-phase1-1220a/dump/checkpoint/step-17030
# Node-local caches (lost with the node, rebuilt on demand).
export HF_HOME=/mnt/nvme/charlie-p3/hf
export HF_DATASETS_CACHE=/mnt/nvme/charlie-p3/hf-datasets
export TRITON_CACHE_DIR=/mnt/nvme/charlie-p3/triton
export TORCHINDUCTOR_CACHE_DIR=/mnt/nvme/charlie-p3/inductor
mkdir -p "$HF_DATASETS_CACHE" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
export WORKERS=${WORKERS:-96}
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
ulimit -c 0
