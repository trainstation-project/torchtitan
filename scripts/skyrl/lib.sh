# Shared helpers for the SkyRL launch scripts in this directory. Source it; do not run it.
#
# An experiment script sets SKYRL_COMMIT (and SKYRL_UV_EXTRA for NVIDIA), sources this file, calls
# skyrl_setup, and then runs SkyRL with "${SKYRL_PYTHON[@]}" -m <module> ...
#
# SkyRL is used as a package pinned to a git commit, not forked into this repo. skyrl_setup:
#   1. finds or makes a checkout of SkyRL at SKYRL_COMMIT,
#   2. picks how to run Python for the platform (SKYRL_PYTHON),
#   3. makes RUN_DIR and writes launch_info.txt there: torchtitan and SkyRL commits (with diffs if
#      either tree is dirty), platform, package versions, and the command line; copies the script there.
#
# Environment (all optional):
#   SKYRL_DIR        an existing SkyRL checkout to use as-is instead of SKYRL_COMMIT, e.g. while
#                    developing SkyRL. Its HEAD and any local diff are recorded.
#   SKYRL_CACHE_DIR  where pinned checkouts live, one per commit (default ~/.cache/skyrl)
#   SKYRL_REPO       SkyRL remote (default https://github.com/skyrl-project/SkyRL); a script that pins a
#                    commit on a fork sets it before sourcing this file
#   RUN_ROOT         parent of run directories (default <torchtitan>/outputs/skyrl)
#   PLATFORM         rocm or cuda (default: rocm if /dev/kfd exists, else cuda)
#   GPUS             GPUs to use, e.g. 0,1,2,3,4,5 to leave 6 and 7 free (default: all). Sets NUM_GPUS.
#                    On ROCm it must be 0..N-1: see _skyrl_gpus.

TORCHTITAN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${SKYRL_REPO:=https://github.com/skyrl-project/SkyRL}"
: "${SKYRL_CACHE_DIR:=${HOME}/.cache/skyrl}"
: "${RUN_ROOT:=${TORCHTITAN_DIR}/outputs/skyrl}"

# Checks out SkyRL at SKYRL_COMMIT under SKYRL_CACHE_DIR unless SKYRL_DIR is set. Sets SKYRL_DIR.
_skyrl_checkout() {
    if [[ -n "${SKYRL_DIR:-}" ]]; then
        SKYRL_DIR="$(cd "${SKYRL_DIR}" && pwd)"
        echo "Using SkyRL checkout ${SKYRL_DIR} as-is (SKYRL_DIR is set; SKYRL_COMMIT ignored)" >&2
        return
    fi
    if [[ ! "${SKYRL_COMMIT:-}" =~ ^[0-9a-f]{40}$ ]]; then
        echo "SKYRL_COMMIT must be a full 40-character commit hash, got '${SKYRL_COMMIT:-}'" >&2
        return 1
    fi
    SKYRL_DIR="${SKYRL_CACHE_DIR}/${SKYRL_COMMIT}"
    if [[ ! -d "${SKYRL_DIR}/.git" ]]; then
        echo "Fetching SkyRL ${SKYRL_COMMIT} into ${SKYRL_DIR}" >&2
        local tmp="${SKYRL_DIR}.tmp.$$"
        rm -rf "${tmp}"
        mkdir -p "${tmp}"
        git -C "${tmp}" init -q
        # GitHub serves any commit by hash, including ones only reachable from a PR ref.
        git -C "${tmp}" fetch -q --depth 1 "${SKYRL_REPO}" "${SKYRL_COMMIT}"
        git -C "${tmp}" checkout -q --detach FETCH_HEAD
        mv "${tmp}" "${SKYRL_DIR}"
    fi
}

# Sets SKYRL_PYTHON: the command that runs Python with SkyRL importable.
_skyrl_python() {
    if [[ -z "${PLATFORM:-}" ]]; then
        if [[ -e /dev/kfd ]]; then PLATFORM=rocm; else PLATFORM=cuda; fi
    fi
    case "${PLATFORM}" in
    rocm)
        # The ROCm image carries the whole stack (ROCm torch, vLLM, TransformerEngine, megatron) in its
        # system Python. Put this checkout on top of it without touching dependencies. `uv run
        # --isolated` would resolve SkyRL's lock, which is CUDA wheels.
        SKYRL_PYTHON=(python)
        local installed
        installed="$(python -c 'import os, skyrl; print(os.path.dirname(os.path.dirname(os.path.abspath(skyrl.__file__))))' 2>/dev/null || true)"
        if [[ "${installed}" != "${SKYRL_DIR}" ]]; then
            echo "Installing SkyRL from ${SKYRL_DIR} (editable, --no-deps; was: ${installed:-not installed})" >&2
            python -m pip install -q --root-user-action=ignore --no-deps -e "${SKYRL_DIR}" -e "${SKYRL_DIR}/skyrl-gym"
        fi
        # The image's dependencies were installed from the uv.lock of the SkyRL commit it was built from.
        # A checkout with another lock may need packages or versions the image does not have.
        local image_lock="${SKYRL_IMAGE_LOCK:-/workspace/SkyRL/uv.lock}"
        if [[ -f "${image_lock}" ]] && ! cmp -s "${image_lock}" "${SKYRL_DIR}/uv.lock"; then
            echo "WARNING: ${SKYRL_DIR}/uv.lock differs from the image's ${image_lock}; the image may lack" \
                "dependencies this SkyRL commit needs. Use an image built from this commit." >&2
        fi
        ;;
    cuda)
        # SkyRL's own lock resolves the CUDA stack into an isolated environment.
        SKYRL_PYTHON=(uv run --isolated --directory "${SKYRL_DIR}" --extra "${SKYRL_UV_EXTRA:?set SKYRL_UV_EXTRA, e.g. megatron or fsdp}" python)
        ;;
    *)
        echo "PLATFORM must be rocm or cuda, got '${PLATFORM}'" >&2
        return 1
        ;;
    esac
}

# Restricts the run to GPUS and sets NUM_GPUS from it.
_skyrl_gpus() {
    [[ -n "${GPUS:-}" ]] || return 0
    local -a ids
    IFS=, read -r -a ids <<< "${GPUS}"
    NUM_GPUS="${#ids[@]}"
    if [[ "${PLATFORM}" == rocm ]]; then
        # Ray detects AMD GPUs through HIP_VISIBLE_DEVICES only. The ROCm image turns off Ray's per-process
        # masks (RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1), and SkyRL then uses the GPU id Ray assigns
        # as the device index, which only lines up with the visible devices when they are 0..N-1.
        local expected
        expected="$(seq -s, 0 $((NUM_GPUS - 1)))"
        if [[ "${GPUS}" != "${expected}" ]]; then
            echo "On ROCm GPUS must be 0..N-1 (here ${expected}), got ${GPUS}" >&2
            return 1
        fi
        export HIP_VISIBLE_DEVICES="${GPUS}"
    else
        export CUDA_VISIBLE_DEVICES="${GPUS}"
    fi
}

# Prints "<commit>" or "<commit>-dirty" for a git tree, and saves its diff and status to $2 when dirty.
# Untracked files count: an experiment script not yet committed is not reproducible from the commit.
_git_state() {
    local dir="$1" diff_file="$2" sha status
    sha="$(git -C "${dir}" rev-parse HEAD)"
    status="$(git -C "${dir}" status --porcelain)"
    if [[ -n "${status}" ]]; then
        { echo "${status}"; echo; git -C "${dir}" diff HEAD; } > "${diff_file}"
        echo "${sha}-dirty"
    else
        echo "${sha}"
    fi
}

# 40-character commit to 12, keeping a -dirty suffix.
_short() {
    local suffix=""
    [[ "$1" == *-dirty ]] && suffix="-dirty"
    echo "${1:0:12}${suffix}"
}

# Usage: skyrl_setup <experiment name> "$@"
# Sets SKYRL_DIR, SKYRL_PYTHON, RUN_NAME, RUN_DIR, and NUM_GPUS when GPUS is given; exports WANDB_TAGS
# with both commits. A script that runs a module from SkyRL's examples/ (not an installed package)
# must cd to SKYRL_DIR first.
skyrl_setup() {
    local experiment="$1"
    shift
    _skyrl_checkout
    _skyrl_python
    _skyrl_gpus
    : "${RUN_NAME:=${experiment}_$(date +%Y%m%d_%H%M%S)}"
    RUN_DIR="${RUN_ROOT}/${experiment}/${RUN_NAME}"
    mkdir -p "${RUN_DIR}"

    local tt skyrl
    tt="$(_git_state "${TORCHTITAN_DIR}" "${RUN_DIR}/torchtitan.diff")"
    skyrl="$(_git_state "${SKYRL_DIR}" "${RUN_DIR}/skyrl.diff")"
    {
        echo "date: $(date -Is)"
        echo "host: $(hostname)"
        echo "platform: ${PLATFORM}"
        echo "gpus: ${GPUS:-all}"
        echo "torchtitan_commit: ${tt}"
        echo "skyrl_commit: ${skyrl}"
        echo "skyrl_dir: ${SKYRL_DIR}"
        if [[ "${PLATFORM}" == rocm ]]; then
            python -c 'import torch, vllm; print(f"torch: {torch.__version__} (hip {torch.version.hip})"); print(f"vllm: {vllm.__version__}")'
        fi
        echo "command: $(printf '%q ' "$0" "$@")"
    } > "${RUN_DIR}/launch_info.txt"
    cat "${RUN_DIR}/launch_info.txt" >&2
    # The script as it ran, readable without checking out the commit.
    cp "$0" "${RUN_DIR}/"

    # Tag the W&B run with the commits, so a run links back to the code that made it.
    export WANDB_TAGS="${WANDB_TAGS:+${WANDB_TAGS},}torchtitan-$(_short "${tt}"),skyrl-$(_short "${skyrl}")"
}
