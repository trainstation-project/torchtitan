#!/bin/bash
# 12/23: the two 12/22 -iflast mixes plus the new TB2.1 terminal sets (tokenize_tb_1223.sh: terminaltraj, and
# terminal-lego as uploaded at revision 29e0bf3d, about half of it), 2 copies per pass like the other terminal sets:
# mix-p3-1222-clean-rts-good-iflast-tb1223 (the launch mix: the -iflast launch mix plus these) and mix-p3-1222-rts-good-iflast-tb1223 (its twin
# without the verifier-access filter). The terminal sets are unfiltered in both, as in the 12/22 mixes.
. /mnt/shared/charlie/phase3/env.sh
cd $P3/tok
S="math_k4=math_k4 nemotron_math_v4=nemotron_math_v4 omr=omr code_pool4=code_pool4 ocr2=ocr2 rstar_seed=rstar_seed if_sft_v2=if_sft_v2_last"
TERM="term-tmax=c1222-tmax-cleaned:2 term-calibforge=c1222-calibforge-cleaned:2 term-facet=c1222-facet-cleaned:2
      term-termigen=c1222-termigen-cleaned:2 term-terminaltraj=c1223-terminaltraj:2 term-terminal-lego=c1223-terminal-lego:2"
CLEAN="swe-scale-swe=clean-scale-swe:2 swe-rebench-v2.1=clean-swe-rebench-v2.1:2 swe-openswe=clean-openswe:2
       swe-openswe-goldeval=clean-openswe-goldeval:2 swe-v2-extra-py=clean-swe-rebench-v2-extra-py:2
       swe-mimo-code=clean-mimo-code:2"
ALL="swe-scale-swe=all-scale-swe:2 swe-rebench-v2.1=all-swe-rebench-v2.1:2 swe-openswe=all-openswe:2
     swe-openswe-goldeval=c1222-openswe-goldeval:2 swe-v2-extra-py=c1222-swe-rebench-v2-extra-py:2
     swe-mimo-code=c1222-mimo-code:2"
M=$TT/scripts/gpt_trainstation/phase3/make_mix.py
$PY $M --out mix-p3-1222-clean-rts-good-iflast-tb1223 $S $CLEAN $TERM rts-resolved=clean-rts-otr-resolved:2 rts-good=clean-rts-otr-good:2
$PY $M --out mix-p3-1222-rts-good-iflast-tb1223 $S $ALL $TERM rts-resolved=all-rts-otr-resolved:2 rts-good=all-rts-otr-good:2
echo MIXTB1223 DONE
