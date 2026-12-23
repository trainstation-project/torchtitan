# data_prep_1223: the Phase 3 launch mix

These scripts build the data folder the Phase 3 launch reads (`$TOK/mix-p3-1223-keepupstream/train/*.parquet`),
from Hugging Face sources at pinned revisions. `sets.tsv` lists every set: its source, revision, filters and copies per pass.

```
cd /mnt/shared/charlie/phase3/<checkout>/scripts/gpt_trainstation/phase3/data_prep_1223
bash build_all.sh                    # download.sh, single_turn.sh, agentic.sh, mix.sh -> $TOK/mix-p3-1223-keepupstream
UPSTREAM_FETCH=drop bash agentic.sh  # optional: also drop the upstream_fetch rollouts (see below)
UPSTREAM_FETCH=drop bash mix.sh      # -> $TOK/mix-p3-1223
```

Defaults are in `common.sh`. Outputs go to `$P3/raw-1223`, `$P3/conv-1223` and `$P3/tok-1223`, where `P3` is
`/mnt/shared/charlie/phase3`. The scripts never write over `tok/` or the older mixes.

| file | what it does |
|---|---|
| `sets.tsv` | one row per set: name, kind (single, agentic or source), copies per pass, repo, revision, raw folder, files, filters |
| `common.sh` | paths, the tokenizer, the tools file and the `sets <kind>` reader |
| `download.sh` | downloads each repo at its revision into `$RAW/<raw>`; skips a folder whose `REVISION` file matches |
| `single_turn.sh` | the 7 single-turn sets: the data plan's filters (`../convert_single_turn.py`), then `scripts/data/prepare_qwen4_sft.py` |
| `if_sft_v2_from_granite.py` | decodes if-sft-v2's Granite-tokenized rows back to chat messages |
| `swe_tag_drops.py` | builds the per-source drop lists from William's tags |
| `agentic.sh` | the 14 agentic sets: `../tokenize_traces.py` with the filters below |
| `mix.sh` | links the sets into `$TOK/mix-p3-1223-keepupstream` (`../make_mix.py`), prints tokens per pass and steps |
| `build_all.sh` | runs all of the above |

## The mix

The launch mix is `mix-p3-1223-keepupstream` (Charlie, 12/23: keep the upstream_fetch rollouts, see below). It has
one pass of the single-turn sets and two copies of each agentic set, in 28,531,444,665 tokens. That is 3,887 steps
of 7,340,032 tokens. Training does 2 passes, so `--training.steps 7774`. The name is the build's: the folder was
built before the choice and is used as is.

Eval rows sit in each set's `eval/` and are not read by the training loader. The split is per set and by task
prompt: 0.2% of prompts for the single-turn sets (`prepare_qwen4_sft.py --eval-fraction 0.002`), 1% for the agentic
sets (`tokenize_traces.py`'s default).

## Single-turn sets

The filters of the mid-train data plan are unchanged from the 12/22 build, and the output is byte-identical to it.

| set | source | filter | train rows | tokens |
|---|---|---|---|---|
| math_k4 | shuo-yuan/granite-sft-math-speciale-k4 | used as is | 143,472 | 1.75B |
| code_pool4 | shuo-yuan/granite-sft-code-pool4 | used as is | 211,694 | 1.66B |
| nemotron_math_v4 | nvidia/Nemotron-SFT-Math-v4 | CoT rows without tools; at most 32,768 tokens | 244,045 | 1.81B |
| omr | nvidia/OpenMathReasoning (cot) | solve rate at most 0.3, 5k-32k tokens, at most 4 per problem, no problem that Nemotron-SFT-Math-v4 has | 116,492 | 1.18B |
| ocr2 | nvidia/OpenCodeReasoning-2 (python) | pass rate 1, questions from the TACO/APPS/CodeContests/Codeforces sources; at most 32,768 tokens | 371,747 | 2.81B |
| rstar_seed | microsoft/rStar-Coder (seed_sft) | verified and passed, the plan's per-problem limit, no trace that code_pool4 has | 103,859 | 0.96B |
| if_sft_v2 | trainstation-project/if-sft-v2 | used as is; the loss is on the last assistant turn only (`../last_turn_loss.py`, Charlie, 12/23) | 619,047 | 0.52B |

## Agentic sets: the filters

All agentic sets keep both solved and unsolved rollouts (`--outcomes all`). Every agentic set gets these four:

- **Fewer than 2 assistant turns** (`--min-assistant-turns 2`): drops rollouts that crashed or stopped after one
  reply. This drops nothing in this build. The 1,080 such rollouts (swe-rebench-v2.1 1,063, scale-swe 12,
  mimo-code 3, openswe 2) are also dropped by the rules on William's tags, so the tag drops remove them first.
- **Identity claims** (`--drop-identity`): drops a rollout whose assistant says it is Qwen or Tongyi ("I am Qwen",
  "my name is Qwen", "Qwen, an AI assistant created by Alibaba"). The rule is first person only, so a task that
  mentions Qwen in its files stays. A scan of all raw traces found 4 real claims and 1 false match (calibforge, a
  task about a Qwen system prompt). 2 are dropped by this rule; the other 2 were already dropped by the tag rules.
- **Rejected turns masked** (`--mask-rejected-turns`): when the harness rejected an assistant turn, none of its
  tool calls ran. The next message then starts with "Your previous response reached the output token limit",
  "Tool call error:" or "Not executed:". Such a turn stays in the context, but its tokens get no loss, as the
  trainstation-project trace cards ask. Each assistant turn is one run of ones in `loss_mask`. A row where the
  number of runs and turns differ raises a ValueError (CPU tests:
  `tests/unit_tests/cpu/components/data/test_tokenize_traces.py`). A rollout whose every assistant turn was
  rejected would have nothing to train on and is dropped; there are none in these sets. The split groups rows by
  their prompt up to the first loss token, so when the first assistant turn is masked, that key moves past the
  turn and the row may land on the other side of the train/eval split from its sibling rollouts of the same task.
  40 raw rollouts have a rejected first turn: scale-swe 1, v2.1 3, openswe 4, extra-py 1, tmax 2, calibforge 24,
  termigen 1, terminaltraj 1, terminal-lego 3.
  Known slip of this build: in the six SWE sets the harness does not store the rejected reply, so the turn masked
  there is the valid turn before the notice (429 turns, about 341k loss tokens, about 0.01 percent of the SWE loss
  tokens).
- **Existing tokenizer rules** (`scripts/data/prepare_qwen4_sft.py`):
  - drop rows longer than 131,072 tokens;
  - drop rows with no reasoning in any turn;
  - drop rows whose text contains chat-template control strings.

Two more filters apply to some sets only:

- **Verifier access** (`--drop-verifier-access`, `../verifier_access.py`; Charlie, 12/23: "Filter it. Drop the
  twin."): used on the 6 SWE sets and the 2 RTS sets. It drops a rollout when one of its commands does any of:
  - names `/tests` as an absolute path;
  - names `/logs/verifier`;
  - searches the filesystem for `test_patch` or `solution` files, or names `FAIL_TO_PASS` / `PASS_TO_PASS`.

  "The twin" is the earlier mix built without this filter; it is gone. The terminal sets do not get this filter.
  Alex's cleaning rounds r8 and r12 already cover verifier access there, and the rule's few hits on them were
  mostly an agent writing its own `test_patch_*.py`.
- **William's tags** (`swe_tag_drops.py`, the 6 SWE sets only): from
  [trainstation-project/qwen4-35b-a3b-miniswe-traces-tags](https://huggingface.co/datasets/trainstation-project/qwen4-35b-a3b-miniswe-traces-tags)
  at be24f38b. The tags cover all 220,787 of our SWE rollouts, joined on `trial_name`. The build drops a rollout
  when it is:
  - `broken`: a harness exception, or an exit status other than Submitted;
  - `verified_13gram`: the task shares a 13-word span with a SWE-bench Verified problem, so it leaks the eval;
  - `marker`: chat-template control strings in the text or in a command;

  The tags also mark `upstream_fetch`: "a command that downloads the task repository from GitHub (the rule our
  earlier SFT prep dropped rows for)". The card says the agent phase was offline, so these fetches failed. We keep
  these rollouts (Charlie, 12/23). `UPSTREAM_FETCH=drop` drops them too and builds `mix-p3-1223` (26.75B tokens per
  pass, `--training.steps 7290`).

Per source, the tag rules hit:

| source | rollouts | broken | verified_13gram | marker | upstream_fetch | drop (launch) | drop with upstream_fetch |
|---|---|---|---|---|---|---|---|
| scale-swe | 62,608 | 136 | 84 | 7 | 3,349 | 227 | 3,554 |
| v2.1 | 79,852 | 1,188 | 1,956 | 8 | 8,222 | 3,115 | 11,209 |
| openswe | 58,947 | 627 | 1,392 | 34 | 9,194 | 2,027 | 10,968 |
| openswe-goldeval | 6,904 | 54 | 204 | 1 | 959 | 258 | 1,192 |
| v2-extra-py | 6,588 | 3 | 304 | 2 | 906 | 308 | 1,186 |
| mimo-code | 5,888 | 225 | 48 | 5 | 0 | 278 | 278 |

A rollout can carry more than one tag, so the rule counts add up to more than the drops.

## Agentic sets: counts

These are the counts of the launch mix (`mix-p3-1223-keepupstream`). "Other drops" are the existing tokenizer
rules: too long, no reasoning, control strings. Tokens are those of the train split; each set has 2 copies per pass.

| set | rollouts in | tag drops | verifier access | identity | other drops | rows out (train + eval) | tokens | supervised tokens | masked turns | masked loss tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| swe-scale-swe | 62,608 | 227 | 260 | 0 | 369 | 61,752 | 1,379,273,938 | 665,246,043 | 34 | 24,001 |
| swe-rebench-v2.1 | 79,852 | 3,115 | 529 | 1 | 373 | 75,834 | 1,942,342,407 | 960,259,337 | 173 | 137,505 |
| swe-openswe | 58,947 | 2,027 | 672 | 1 | 272 | 55,975 | 1,719,005,818 | 841,508,849 | 161 | 110,695 |
| swe-openswe-goldeval | 6,904 | 258 | 59 | 0 | 34 | 6,553 | 164,803,265 | 77,230,209 | 10 | 9,626 |
| swe-v2-extra-py | 6,588 | 308 | 210 | 0 | 52 | 6,018 | 221,184,347 | 118,493,071 | 33 | 28,322 |
| swe-mimo-code | 5,888 | 278 | 33 | 0 | 8 | 5,569 | 179,095,242 | 87,931,071 | 18 | 30,554 |
| term-tmax | 50,167 | - | - | 0 | 33 | 50,134 | 557,623,319 | 303,172,324 | 472 | 2,876,674 |
| term-calibforge | 18,626 | - | - | 0 | 41 | 18,585 | 448,056,364 | 237,566,033 | 1,706 | 12,236,195 |
| term-facet | 23,466 | - | - | 0 | 6 | 23,460 | 473,699,759 | 165,307,771 | 610 | 2,412,104 |
| term-termigen | 12,924 | - | - | 0 | 14 | 12,910 | 165,996,014 | 77,186,379 | 337 | 2,393,923 |
| term-terminaltraj | 6,688 | - | - | 0 | 13 | 6,675 | 68,347,739 | 30,646,427 | 372 | 75,787 |
| term-terminal-lego | 25,200 | - | - | 0 | 117 | 25,083 | 157,377,520 | 76,427,121 | 59 | 282,411 |
| rts-resolved | 17,019 | - | 1,643 | 0 | 83 | 15,293 | 275,783,364 | 157,950,101 | 0 | 0 |
| rts-good | 49,908 | - | 4,017 | 0 | 356 | 45,535 | 1,164,214,000 | 702,540,052 | 0 | 0 |

With `UPSTREAM_FETCH=drop` the SWE rows are (rollouts in, tag drops, verifier access, identity, other, rows out):
scale-swe 62,608, 3,554, 191, 0, 267, 58,596; v2.1 79,852, 11,209, 311, 1, 242, 68,089; openswe 58,947, 10,968,
448, 1, 198, 47,332; goldeval 6,904, 1,192, 33, 0, 22, 5,657; extra-py 6,588, 1,186, 135, 0, 40, 5,227; mimo-code
unchanged. The other sets are the same in both modes.

Compared with the 12/22-12/23 launch mix (`tok/mix-p3-1222-clean-rts-good-iflast-tb1223`, 28.84B tokens per pass,
7,860 steps):

- the SWE sets lose the tag drops. Train rows, old -> new:
  - scale-swe 61,290 -> 61,133
  - v2.1 77,056 -> 75,074
  - openswe 57,248 -> 55,414
  - goldeval 6,727 -> 6,485
  - extra-py 6,243 -> 5,958
  - mimo 5,779 -> 5,513
- the terminal sets keep their rows. They differ by at most 3 because of the moved split key of the rows with a
  rejected first turn (above). Masking lowers their supervised tokens, most in calibforge (249.9M -> 237.6M).
- all single-turn sets and both RTS sets are byte-identical to the 12/22 build, compared file by file.

## The terminal sets (Alex)

The six `term-*` sets are trainstation-project's `*-qwen4-35b-a3b-msa-traces-cleaned` sets. They are cleaned by
selection only: Alex's cleaning rounds (r4-r14, listed on each dataset card) drop rollouts and never edit a
message. Rounds r8 and r12 cover verifier access. We use them as published at the revisions in
`sets.tsv`. terminal-lego is pinned at 29e0bf3d. The cards ask that harness-rejected turns get no loss, which
`--mask-rejected-turns` now does.

## The RTS sets (Harshit)

- `rts-resolved` is the `rts-resolved-*` files of Harshit Varma's
  [hrshtv/open-terminal-traces](https://huggingface.co/datasets/hrshtv/open-terminal-traces) at 620b320b. These are
  rollouts on the Recursive-Task-Synthesis tasks (Zhongzhi1228/Recursive-Task-Synthesis, CC-BY-4.0) whose task
  verifier passed.
- `rts-good` is the "likely good" failed rollouts of the same source: the verifier failed, but the agent's own
  checks passed, or the task was solved in another rollout. The selection is not in this repo (Charlie, 12/23).
  It is published with its code, rules and counts at
  [trainstation-project/open-terminal-traces-rts-likely-good](https://huggingface.co/datasets/trainstation-project/open-terminal-traces-rts-likely-good)
  (private, 739715eb; 49,908 rollouts, 1.30B tokens). The card credits Harshit and his sources.

RTS has no harness-rejection messages, so masking changes nothing there.

## What we did not filter, and why

- **William's `recall`, `bench_talk` and `hidden_tests` tags.** They tag 50-96% of the SWE sets' tokens, so
  dropping on them would remove most of the SWE data. They are not leak markers like `verified_13gram`.
- **Unsolved rollouts.** We keep them (`--outcomes all`), as in the 12/22 mixes.
- **Turns with empty reasoning.** A rollout with no reasoning in any turn is dropped. Single turns without reasoning
  stay, because the agent often runs a quick command without thinking first.
- **Verifier access on the terminal sets.** Alex's rounds cover it (see above).
- **William's `upstream_fetch` tag** (Charlie, 12/23: keep for now). The card says these fetches ran offline and failed.
  The tag marks 5-16% of the rollouts of five SWE sets (scale-swe 5.3%, v2.1 10.3%, openswe 15.6%, goldeval 13.9%,
  extra-py 13.8%). `UPSTREAM_FETCH=drop` builds that variant (`mix-p3-1223`, 7,290
  steps).
