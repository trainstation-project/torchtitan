# Source before running TorchTitan with the torch-nightly environment on an MI355X node.
# The venv is a clean torch-nightly venv (torch 2.16.0.dev20261109+rocm10.0; env/setup_env.sh, versions in env/tt216.lock.txt).
# It is used through PATH, not through bin/activate, so the copy does not depend on its original location.
unset LD_LIBRARY_PATH ROCM_PATH HIP_PATH HIP_DEVICE_LIB_PATH HIP_CLANG_PATH PYTHONPATH VIRTUAL_ENV
export SFT_ROOT=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
export TT_VENV=${TT_VENV:-$SFT_ROOT/venvs/tt216}
export TT_REPO=${TT_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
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
export PYTHONPATH=$TT_REPO:$TT_REPO/scripts/granite_sft_tt:$TT_REPO/scripts/granite_reasoning_sft
export HIPKITTENS_LIB=${HIPKITTENS_LIB:-$SFT_ROOT/lib/pt_ext/primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so}
# Node-local caches (lost with the node, rebuilt on demand).
export SFT_SCRATCH=${SFT_SCRATCH:-/mnt/nvme/scratch/sft-repro}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$SFT_SCRATCH/hf-datasets}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$SFT_SCRATCH/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$SFT_SCRATCH/inductor}
mkdir -p "$HF_DATASETS_CACHE" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
ulimit -c 0
