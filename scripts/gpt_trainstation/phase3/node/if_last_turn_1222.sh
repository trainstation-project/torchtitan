#!/bin/bash
# 12/23 (Charlie approved): if_sft_v2 with the loss on the last assistant turn of each row only, as Shubham trained
# it (last_turn_loss.py), then the two 12/22 launch mixes again with it in place of if_sft_v2:
# mix-p3-1222-clean-rts-good-iflast (the launch mix until 12/23, see make_mix_tb_1223.sh) and mix-p3-1222-rts-good-iflast (without the verifier-access
# filter). Same rows and tokens as the mixes without -iflast, so the same steps; tok/if_sft_v2 stays as it was.
. /mnt/shared/charlie/phase3/env.sh
T=$P3/tok
[ -e $T/if_sft_v2_last ] || $PY $TT/scripts/gpt_trainstation/phase3/last_turn_loss.py $T/if_sft_v2 $T/if_sft_v2_last \
    --tokenizer $TOKENIZER 2>&1 | grep -v "Warning\|Calling super"
cd $T
S="math_k4=math_k4 nemotron_math_v4=nemotron_math_v4 omr=omr code_pool4=code_pool4 ocr2=ocr2 rstar_seed=rstar_seed if_sft_v2=if_sft_v2_last"
TERM="term-tmax=c1222-tmax-cleaned:2 term-calibforge=c1222-calibforge-cleaned:2 term-facet=c1222-facet-cleaned:2
      term-termigen=c1222-termigen-cleaned:2"
CLEAN="swe-scale-swe=clean-scale-swe:2 swe-rebench-v2.1=clean-swe-rebench-v2.1:2 swe-openswe=clean-openswe:2
       swe-openswe-goldeval=clean-openswe-goldeval:2 swe-v2-extra-py=clean-swe-rebench-v2-extra-py:2
       swe-mimo-code=clean-mimo-code:2"
ALL="swe-scale-swe=all-scale-swe:2 swe-rebench-v2.1=all-swe-rebench-v2.1:2 swe-openswe=all-openswe:2
     swe-openswe-goldeval=c1222-openswe-goldeval:2 swe-v2-extra-py=c1222-swe-rebench-v2-extra-py:2
     swe-mimo-code=c1222-mimo-code:2"
M=$TT/scripts/gpt_trainstation/phase3/make_mix.py
$PY $M --out mix-p3-1222-clean-rts-good-iflast $S $CLEAN $TERM rts-resolved=clean-rts-otr-resolved:2 rts-good=clean-rts-otr-good:2
$PY $M --out mix-p3-1222-rts-good-iflast $S $ALL $TERM rts-resolved=all-rts-otr-resolved:2 rts-good=all-rts-otr-good:2
echo IFLAST DONE
