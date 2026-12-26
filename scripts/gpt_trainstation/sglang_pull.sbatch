#!/bin/bash
# Convert the SGLang ROCm Docker image to an Apptainer .sif under
# $WORK/containers. CPU only; too long for devel's 30 minutes.
#SBATCH -J sglang-pull
#SBATCH -o %x.%j.out
#SBATCH -p mi2101x
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:00:00

set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"
TAG="${TAG:-v1.0.1-rocm10-mi30x}"
# The unpacked image does not fit the node-local temp space, so build under
# $WORK and remove the scratch folder afterwards.
echo "TMPDIR=$TMPDIR"; df -h "$TMPDIR" /tmp | cat
# Use node-local space when it has room (the unpacked image needs ~60 GB).
free_gb=$(df -BG --output=avail "$TMPDIR" | tail -1 | tr -dc 0-9)
if [ "$free_gb" -ge 80 ]; then
    export APPTAINER_TMPDIR="$TMPDIR/apptainer.$SLURM_JOB_ID"
else
    export APPTAINER_TMPDIR="$WORK/containers/tmp.$SLURM_JOB_ID"
fi
echo "APPTAINER_TMPDIR=$APPTAINER_TMPDIR"
mkdir -p "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT TERM
out="$WORK/containers/sglang-$TAG.sif"
apptainer pull --force "$out" "docker://lmsysorg/sglang-rocm:$TAG"
ls -la "$out"
apptainer exec "$out" python3 -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__)"
echo "done $(date -Is)"
