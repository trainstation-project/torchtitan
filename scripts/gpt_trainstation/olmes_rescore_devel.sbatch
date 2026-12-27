#!/bin/bash
# CPU only: re-run code tests on saved OLMES generations (see olmes_rescore_code.py).
# DIRS: space-separated OLMES output folders.
#SBATCH -J olmes-rescore
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -p devel
#SBATCH -t 00:30:00
#SBATCH -o %x.%j.out
set -uo pipefail
source "$WORK/envs/olmes/bin/activate"
cd "$TMPDIR"
HIP_VISIBLE_DEVICES= PYTHONPATH="$WORK/src/olmes" python "$SLURM_SUBMIT_DIR/scripts/gpt_trainstation/olmes_rescore_code.py" $DIRS
