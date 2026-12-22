#!/bin/bash
# Convert and tokenize the public Phase 3.1 sets, then link them into tok/mix-3p1.
. /mnt/shared/charlie/phase3/env.sh
S=$TT/scripts/gpt_trainstation/phase3/prep_single_turn.sh
SETS="math_k4 code_pool4 nemotron_math_v4 rstar_seed omr ocr2"
set -x
for d in $SETS; do bash $S convert $d || echo "CONVERT FAILED $d"; done
for d in $SETS; do bash $S tokenize $d || echo "TOKENIZE FAILED $d"; done
bash $S mix $SETS
echo PIPELINE DONE
