#!/bin/bash
# Build Primus-Turbo (HipKittens attention) against the torch nightly of env.sh, in this image (glibc 2.35), and
# unpack it to $SFT_ROOT/lib/pt_ext without installing it into the venv. About 10 minutes on 48 cores.
# SRC: a checkout of https://github.com/AMD-AGI/Primus-Turbo with its submodules (our runs: commit b3d94ab5);
# SDK: a directory with the _rocm_sdk_devel and flydsl packages of the same ROCm nightly (pip install --target,
# as devel-site/ and flydsl-site/).
set -eo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh"
SRC=${SRC:?set SRC: a Primus-Turbo checkout}
SDK=${SDK:?set SDK: the directory with devel-site/ and flydsl-site/}
B=$SFT_SCRATCH/pt-build
rm -rf "$B"; mkdir -p "$B"
rsync -a --exclude build --exclude "*.egg-info" "$SRC"/ "$B/Primus-Turbo"/ 2>/dev/null || { mkdir -p "$B/Primus-Turbo"; (cd "$SRC" && tar cf - --exclude=./build --exclude="./*.egg-info" .) | (cd "$B/Primus-Turbo" && tar xf -); }
export PYTHONPATH=$SDK/devel-site:$SDK/flydsl-site
export ROCM_HOME=$SDK/devel-site/_rocm_sdk_devel ROCM_PATH=$SDK/devel-site/_rocm_sdk_devel HIP_PATH=$SDK/devel-site/_rocm_sdk_devel
export PATH=$ROCM_HOME/bin:$PATH
export GPU_ARCHS=gfx950 PRIMUS_TURBO_BUILD_HK_MLA=0 MAX_JOBS=${MAX_JOBS:-48}
cd "$B/Primus-Turbo"
python -m pip wheel --no-build-isolation --no-deps -v -w "$B/dist" . > "$B/build.log" 2>&1
OUT=$SFT_ROOT/lib/pt_ext.new
rm -rf "$OUT"; mkdir -p "$OUT"
python -m zipfile -e "$B"/dist/primus_turbo-*.whl "$OUT"
[ -d "$SFT_ROOT/lib/pt_ext" ] && mv "$SFT_ROOT/lib/pt_ext" "$SFT_ROOT/lib/pt_ext.old.$(date +%s)"
mv "$OUT" "$SFT_ROOT/lib/pt_ext"
ls -la "$SFT_ROOT"/lib/pt_ext/primus_turbo/pytorch/_C*.so
echo BUILD_DONE
