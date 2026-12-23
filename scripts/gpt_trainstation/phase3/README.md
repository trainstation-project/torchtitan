# Phase 3 midtraining: data and launch

Phase 3 continues the 3.5B `gpt_trainstation` model from the end of Phase 2 at 128K context on chat-format traces:
single-turn reasoning (math, code, instruction following) and agentic traces (SWE and terminal, mini-swe-agent,
Qwen4 teacher). Config: `gpt_trainstation_4b_midtrain_phase3_sft` in
`torchtitan/models/gpt_trainstation/config_registry.py`.

## Pipeline

1. Single-turn sets (`prep_single_turn.sh`): download, filter and convert to chat rows (`convert_single_turn.py`,
   `ocr2_questions.py`), then tokenize with `scripts/data/prepare_qwen4_sft.py`.
2. Agentic traces (`tokenize_traces.py`): `prepare_qwen4_sft.py`'s rendering with a row filter for the
   trainstation-project trace sets (`--outcomes all` keeps failed rollouts too; rows over 128K are dropped).
3. Mix (`make_mix.py`): symlinks each tokenized set into one folder, a chosen number of copies per pass, and
   prints tokens and steps per pass. Agentic sets get 2 copies, single-turn 1, and the run takes 2 passes.
4. Train (`midtrain_phase3.sh`, `midtrain_phase3_4nodes.sh`): `BalancedPackedSFTDataLoader` packs one 128K row
   per GPU and micro-batch; 56 rows (7,340,032 tokens) a step, as in pretraining. The loader's window
   (`--dataloader.window_steps`, default 0) is the micro-batches of one step (7 on 8 GPUs, 2 on 28), so cost
   balancing only moves rows between the GPUs of a step. A relaunch with the same `--dump_folder` resumes from
   the newest checkpoint, data loader included.

The tokenizer is kimi-k3-d1 with digit splitting plus Qwen4's control tokens (`<|im_start|>` 162485,
`<|im_end|>` 162486, `<think>` 162487, `</think>` 162488, `<tool_call>` 162489, `</tool_call>` 162490); rows
whose text contains one of those strings are dropped at tokenization.

## node/

See `LAUNCH.md` for the real 4-node run.


The scripts as run on the MI355X nodes (paths under `/mnt/shared/charlie/phase3`): `env.sh` (venv, tokenizer,
caches), `prepare_single_turn_all.sh`, `tokenize_agentic.sh` (12/21 SWE sets), `tokenize_agentic_1222.sh`
(12/22 sets), `tokenize_rts.sh`, `make_mix_1222.sh`, `tokenize_tb_1223.sh` and `make_mix_tb_1223.sh` (12/23 TB2.1 sets), `run.sh` (one training segment, W&B optional) and
`run_loop.sh` (restarts after a crash).

## 12/22 mix (`mix-p3-1222`)

| set | copies | rows | tokens |
|---|---|---|---|
| math_k4 | 1 | 143,472 | 1.750B |
| nemotron_math_v4 | 1 | 244,045 | 1.813B |
| omr | 1 | 116,492 | 1.184B |
| code_pool4 | 1 | 211,694 | 1.663B |
| ocr2 | 1 | 371,747 | 2.807B |
| rstar_seed | 1 | 103,859 | 0.963B |
| if_sft_v2 | 1 | 619,047 | 0.518B |
| swe-scale-swe | 2 | 61,533 | 1.399B |
| swe-rebench-v2.1 | 2 | 77,552 | 2.014B |
| swe-openswe | 2 | 57,921 | 1.832B |
| swe-openswe-goldeval | 2 | 6,787 | 0.175B |
| swe-v2-extra-py | 2 | 6,453 | 0.243B |
| swe-mimo-code | 2 | 5,811 | 0.190B |
| term-tmax (cleaned) | 2 | 49,630 | 0.557B |
| term-calibforge (cleaned) | 2 | 18,398 | 0.448B |
| term-facet (cleaned) | 2 | 23,224 | 0.474B |
| term-termigen (cleaned) | 2 | 12,781 | 0.166B |

One pass 25.69B tokens (3,501 steps); two passes 51.4B (7,002 steps, the config default). Single-turn 10.70B
unique, agentic 7.49B unique. `mix-p3-1222-rts` adds RTS resolved traces (16,749 rows, 0.317B; 52.7B, 7,174
steps).

## Verifier-access filter (`mix-p3-1222-clean`, `mix-p3-1222-clean-rts`)

`tokenize_traces.py --drop-verifier-access` drops rollouts whose commands list or read `/tests`, read
`/logs/verifier`, or search for grading files (`verifier_access.py`); `node/tokenize_clean_1222.sh` applies it to
the SWE sets and RTS resolved. The terminal sets are kept as in `mix-p3-1222` (at most 26 hits each, mostly false
matches).

| set | rollouts dropped (/tests, /logs/verifier, grading search) | train rows | tokens |
|---|---|---|---|
| scale-swe | 261 (20, 136, 105) | 61,290 | 1.388B |
| swe-rebench-v2.1 | 538 (31, 384, 123) | 77,056 | 1.988B |
| openswe | 694 (50, 432, 212) | 57,248 | 1.795B |
| openswe-goldeval | 61 (3, 41, 17) | 6,727 | 0.172B |
| v2-extra-py | 222 (3, 160, 59) | 6,243 | 0.230B |
| mimo-code | 33 (1, 19, 13) | 5,779 | 0.188B |
| RTS resolved | 1,643 (900, 518, 225) | 15,139 | 0.276B |

| mix | tokens a pass | steps for 2 passes |
|---|---|---|
| `mix-p3-1222` | 25.69B | 7,002 (config default) |
| `mix-p3-1222-rts` | 26.33B | 7,174 |
| `mix-p3-1222-clean` | 25.51B | 6,952 |
| `mix-p3-1222-clean-rts` | 26.06B | 7,102 |
| `mix-p3-1222-clean-rts-good` | 28.39B | 7,736 |
| `mix-p3-1222-rts-good` | 28.91B | 7,878 |
| `mix-p3-1222-clean-rts-good-iflast` | 28.39B | 7,736 |
| `mix-p3-1222-rts-good-iflast` | 28.91B | 7,878 |

## if_sft_v2: loss on the last assistant turn only (`last_turn_loss.py`, `node/if_last_turn_1222.sh`)

Charlie (12/23) approved training if_sft_v2 as Shubham did. `prepare_qwen4_sft.py` puts the loss on every
assistant turn, but if-sft-v2 stores a multi-turn conversation as several rows that share a prefix, one row per
trained turn, and Shubham's SFT (and the merged math/code/IF run, which read its `pretokenized/` copy) trained the
last assistant turn of each row only. The Nemotron-SFT-Instruction-Following-Chat-v3 card, one of its sources, also
says only the last assistant turn should be trained, because earlier turns hold a randomly sampled response.

`last_turn_loss.py` copies `tok/if_sft_v2` to `tok/if_sft_v2_last` with the same rows, split and `input_ids` (checked
file for file) and the loss on the last run of ones only, after checking that every row has as many runs of ones as
assistant turns. 39,816 of 620,288 rows (6.4%) have more than one assistant turn; the loss tokens go from 410,855,955
to 373,156,884 (-9.2%; Shubham's Granite-tokenized copy has 374,761,965, the gap is the tokenizer). The 580,472
single-turn rows are unchanged. The `-iflast` mixes are the 12/22 mixes with `if_sft_v2_last` in place of
`if_sft_v2`: same rows and tokens, so the same steps. `tok/if_sft_v2` and the mixes without `-iflast` stay as they
were.

## RTS "likely good" failed rollouts (`node/tokenize_rts_good_1222.sh`)

Charlie (12/22): include RTS resolved and the failed rollouts that the rules of `rts-filter/bucket.py` put in the
"keep" bucket: no infra rule (harness exception, sandbox errors, repeated install / network / service errors)
or degenerate rule (limit hit, loops, format errors, cut-off turns) fired first, and either the task was solved
by another rollout (4,578) or the agent's last test-like command reported a pass (45,330). 49,908 rollouts;
none is over 131,072 tokens (longest 109,798).

| part | train rows | tokens (unique) |
|---|---|---|
| RTS resolved, filtered | 15,139 | 0.276B |
| RTS likely good, filtered (4,017 verifier-access and 356 control-token rows dropped) | 45,079 | 1.164B |
| RTS likely good, unfiltered | 49,024 | 1.292B |

With the likely-good part at 2 passes (1 copy) instead of 4, `mix-p3-1222-clean-rts-good` would be 27.23B a pass,
7,419 steps (not built).

Pass the steps with `--training.steps` when using a mix other than `mix-p3-1222`. Every mix has an eval split
(`eval/`, 1% of rows by task); train row counts in each mix folder are twice the table's for the agentic sets.

## 12/23 TB2.1 terminal sets (`node/tokenize_tb_1223.sh`, `node/make_mix_tb_1223.sh`)

Alex's TB2.1 collection (`trainstation-project/terminal-bench-21-traces`, 137,071 rollouts, 66.4% solved) adds two
sets to the four already in the 12/22 mixes; the four have the same revisions as on 12/22. terminal-lego was still
being uploaded (about half), so it is pinned at the revision below; a top-up should tokenize only the rows after it.
Same tokenizer, tools and settings as the other terminal sets (all rollouts kept, effort high).

| set | revision | rollouts (solved / not) | train rows | tokens | supervised | max len | dropped |
|---|---|---|---|---|---|---|---|
| terminaltraj | ad356cf8 | 6,688 (5,518 / 1,170) | 6,605 | 68.5M | 30.8M | 120,168 | 10 no reasoning, 3 too long |
| terminal-lego | 29e0bf3d | 25,200 (24,258 / 942) | 24,831 | 157.3M | 76.7M | 121,258 | 117 no reasoning |

`--drop-verifier-access` drops 0 and 3 rollouts (`-noverif` twins, not used). Checks as in the 12/22 sets: 10/10
sampled rows re-render id for id, one think pair per assistant turn, tools equal to the mini-swe-agent file, no
control strings; 2 terminal-lego turns are empty and a few tool calls are malformed, as the teacher wrote them.

| mix | one pass | steps (2 passes) |
|---|---|---|
| `mix-p3-1222-clean-rts-good-iflast-tb1223` (**the launch mix**, Charlie 12/23: `-iflast` plus the two sets at 2 copies) | 28.84B | 7,860 |
| `mix-p3-1222-rts-good-iflast-tb1223` (without the verifier-access filter) | 29.36B | 8,002 |

The launch mix has exactly the files of `mix-p3-1222-clean-rts-good-iflast` plus 4 train links (2 copies of each
new set) and 2 eval links. One pass is 28.84B tokens: single-turn 10.70B (1 copy) and agentic 18.15B (9.07B unique,
2 copies); two passes train 57.69B tokens in 7,860 steps (pass 1 ends at step 3,930). Pass `STEPS=7860`: the
launcher defaults to 7002.
