#!/bin/bash
# 12/22 Phase 3 mix: single-turn sets once and agentic sets twice per pass, so 2 passes = 2 and 4 epochs.
# mix-p3-1222: 25.69B tokens a pass (3501 steps); mix-p3-1222-rts adds Harshit's resolved RTS traces (26.33B, 3587).
. /mnt/shared/charlie/phase3/env.sh
cd $P3/tok
S="math_k4=math_k4 nemotron_math_v4=nemotron_math_v4 omr=omr code_pool4=code_pool4 ocr2=ocr2 rstar_seed=rstar_seed if_sft_v2=if_sft_v2"
A="swe-scale-swe=all-scale-swe:2 swe-rebench-v2.1=all-swe-rebench-v2.1:2 swe-openswe=all-openswe:2
   swe-openswe-goldeval=c1222-openswe-goldeval:2 swe-v2-extra-py=c1222-swe-rebench-v2-extra-py:2
   swe-mimo-code=c1222-mimo-code:2 term-tmax=c1222-tmax-cleaned:2 term-calibforge=c1222-calibforge-cleaned:2
   term-facet=c1222-facet-cleaned:2 term-termigen=c1222-termigen-cleaned:2"
M=$TT/scripts/gpt_trainstation/phase3/make_mix.py
$PY $M --out mix-p3-1222 $S $A
$PY $M --out mix-p3-1222-rts $S $A rts-resolved=all-rts-otr-resolved:2
