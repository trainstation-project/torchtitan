# Data preparation for the math and code SFT sets

`./prepare_data.sh math|code` runs the steps below (after `./setup.sh`); all outputs go to `$SFT_WORK`. No data was generated and nothing was distilled:
every row is an existing public reasoning trace that was selected, re-rendered with the eval
prompt, and verified. All counts are from the `stats.json` next to each dataset.

Row format (both domains): parquet with `uuid, problem, expected_answer, source, messages,
n_tokens`. `messages` is the chat the model is trained on: the user turn is byte-identical to what
the eval harness sends for that kind of problem; the assistant turn carries `reasoning_content`
(the trace) and `content` (the final answer). Loss is on the assistant turn only.

## Math: `data_math_speciale_k4_v1` (143,761 rows, 1.681B tokens, 42,484 problems)

### Sources

| Source | File used | Traces kept from | License |
|---|---|---|---|
| [nvidia/Nemotron-SFT-Math-v3](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v3) | `data/train.jsonl`, no-tool rows | DeepSeek-V3.2-Speciale | CC BY 4.0 / CC BY-SA 4.0 |
| [nvidia/Nemotron-Cascade-2-SFT-Data](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data) | `math/math_notool.jsonl` | DeepSeek-V3.2-Speciale rows only | NVIDIA Open Model License |

Problems in both come from AoPS and Math StackExchange (via Nemotron-Math-v2). Only one trace
generator is used because, among the 13 math sets tried one at a time, the generator mattered more
than anything else (see RESULTS.md, Table 1).

### Steps and counts

| Step | Script | Math-v3, integer answers | Math-v3, non-integer answers | Cascade-2 |
|---|---|---|---|---|
| Raw no-tool traces | - | 159,980 | 737,472 | 1,994,901 |
| Select: complete trace, one `</think>`, up to 8 shortest traces per problem, <= 130K chars | `prepare_more_math.py` | | | |
| Align: final answer ends in exactly one `\boxed{}`; integer (or, non-integer set, string-equal to the reference) | `align_math.py` | 78,787 | 90,399 | 171,617 |
| Clean (MATH-STD, below) | `clean_math.py` | 72,218 | 84,362 | 155,313 |
| Leak gate (rows dropped) | `analysis/leak_scan.py --drop` | 5 | 0 | 6 |
| Pool (below) | `mix_data.py` | 874 | 53,028 | 89,859 |

**MATH-STD** (`clean_math.py`; drop counts for the three sets in the same order):

- longer than 32,768 tokens: 5,724 / 4,871 / 14,647
- statement shows the answer (boxed value, "Answer:" line, hidden block): 229 / 292 / 495
- statement needs a figure that is not there: 381 / 638 / 830
- the eval's own AIME grader does not accept the trace's final answer against the dataset
  reference: 134 / - / - (integer set; the non-integer set uses exact string match in the align step)
- fill-in-the-blank items, worked solutions in the statement, translation notes, non-Latin text,
  tables/markup, source labels that could not be removed: a few hundred per set
- rewritten, not dropped: leading task labels ("Problem 4.", "12.", "(5 points)") and
  "Proposed by" credits are stripped: 299 / 90 / 418 rows
- the user turn is then rebuilt as `<statement>\nPlease reason step by step, and put your final
  answer within \boxed{}.`, exactly as the eval does.

**Pool** (`MIX_MAX_PER_PROBLEM=4 MIX_ANSWER_MAJORITY=1 mix_data.py`), 311,893 rows in:

1. group by normalized problem text (42,618 problems);
2. answer vote: traces that disagree with the most common answer of their problem are dropped
   (268); problems without a strict majority are dropped whole (134 problems, 1,356 traces);
3. identical traces are dropped (70,097: Cascade-2 re-releases most Math-v3 integer traces, which
   is why only 874 rows are credited to that set);
4. the 4 shortest remaining traces of each problem are kept;
5. rows are ordered by a hash of the uuid and written as 8 shards. Held-out: 400 rows per input.

### Decontamination against AIME 2025 / 2026

- `analysis/leak_scan.py --drop` on every source set (11 rows removed in total).
- `analysis/leak_audit.py math` on the final set: max 8-gram containment of an AIME problem in a
  training problem 0.38, 4-gram 0.45, no mention of the benchmark names. Top matches read by hand.
- `analysis/leak_closest_question.py` (order-free, catches paraphrase): for none of the 60 AIME
  problems does the closest training question carry the AIME answer.
- `analysis/leak_fulltext_scan.py` (question, reasoning and answer of every row): at most 43% of an
  AIME problem's 7-word windows in one row, all of it contest boilerplate.
- Not covered: a fully reworded copy, and whether the trace generator itself saw AIME.

## Code: `data_code_pool4_aligned_v2` (212,118 rows, 1.645B tokens, 171,865 problems)

### Sources

| Source | Part used | Rows / tokens in the final set | License |
|---|---|---|---|
| [microsoft/rStar-Coder](https://huggingface.co/datasets/microsoft/rStar-Coder) | `seed_sft/` (20 shards), `synthetic_sft/` (15 shards) | 145,910 / 891M | CC BY 4.0 |
| [nvidia/Nemotron-Post-Training-Dataset-v1](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) | `data/code-*` (24 shards) | 31,850 / 400M | CC BY 4.0 |
| [a-m-team/AM-Thinking-v1-Distilled](https://huggingface.co/datasets/a-m-team/AM-Thinking-v1-Distilled) | `code.jsonl` | 29,976 / 318M | see dataset card |
| [nvidia/Nemotron-SFT-Competitive-Programming-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2) | `python_00` | 4,382 / 35M | see dataset card |

These are the four sets that each reached 32-33 on LiveCodeBench v6 when trained alone
(RESULTS.md, Table 2).

### Steps (CODE-STD)

`prepare_more_code.py collect` -> `verify_more_code.py` -> `prepare_more_code.py finalize` ->
`analysis/leak_scan.py --drop`. A trace is kept only if:

- it is complete (one `</think>`) and its answer is exactly one Python block;
- the program reads stdin (or, for starter-code problems, defines `class Solution` with the asked
  method), and uses only the standard library;
- neither reasoning nor answer quotes instructions of the source prompt that are no longer in the
  prompt ("Please use python programming language only ...");
- the reasoning does not loop;
- **it passes tests in the eval's own sandbox** (same checker and time limits as the LiveCodeBench
  grader): the dataset's tests where it has them, otherwise the examples of its own statement;
- its problem is not a LiveCodeBench problem (8-gram overlap with any LCB problem below 0.3);
- it fits 32,768 tokens.

The user turn is rebuilt with the LiveCodeBench prompt (system + question + format section), so
training and eval requests have the same form.

| Source | Traces read | Candidates after static filters | Passed in sandbox | Rows in source set | Rows in final set |
|---|---|---|---|---|---|
| rStar-Coder synthetic | - | 311,935 | 132,419 | 131,099 | 145,910 (with seed) |
| rStar-Coder seed | - | - | - | 18,638 | |
| Post-Training-v1 code | 195,310 | 128,621 | 74,761 | 45,594 (4 per problem) | 31,850 |
| AM-Thinking code | 43,681 | 36,172 | 34,822 | 34,358 | 29,976 |
| Nemotron CP v2 (`python_00`) | 183,977 | - | - | 7,294 | 4,382 |

**Pool** (`MIX_MAX_PER_PROBLEM=4 mix_data.py`), 236,983 rows in: group by the question section of
the prompt; drop problems that are held out in any input (1,326 rows); drop identical traces (3);
keep the 4 shortest traces per problem; shuffle by uuid hash into 8 shards.

### Nemotron competitive programming (2% of the set)

Built early in the project with an older chain (step 3 of `prepare_data.sh code`):

    analysis/code_features.py         features of python_00 (difficulty, format, LCB overlap, looping)
    analysis/verify_code.py [cc]      stdin programs on TACO (then CodeContests) tests in the sandbox
    analysis/verify_code_fn.py        function-style answers on call-based TACO tests
    select_code_lcb.py                passing rows, difficulty <= CF 2000, LCB prompt   -> data_code_lcb
    align_code_stdin.py               stdin rows, <= 32,768 tokens, one code block      -> data_code_lcb_stdin32k (41,803)
    clean_code.py                     prompt identical to the eval prompt               -> data_code_lcb_stdin32k_v2
    clean_echo_code.py                drop traces that quote the source prompt          -> data_code_nemocp_clean_v2 (7,294)

80% of these traces quote the source prompt and are dropped by the last step.

### Decontamination against LiveCodeBench v6

- 8-gram overlap filter against all LCB problems at collect time (331 traces dropped in the two
  sets that report it), `leak_scan.py --drop` per source set.
- `analysis/leak_audit.py code` on the final set: max 8-gram containment 0.13, 4-gram 0.23, no
  mention of the benchmark name.

## What was checked when these scripts were moved into the repo

The scripts were run from this directory against the inputs of the original builds, into an empty
working directory, and the outputs compared row by row with the sets the runs trained on:

| Stage | Result |
|---|---|
| Math, one source end to end (Math-v3 integer: select from the 156 GB download, align, clean, leak gate) | identical: 89,103 / 79,610 / 72,978 rows |
| Pooling (`mix_data.py`), both domains | identical rows in identical order |
| Code, AM-Thinking: collect, finalize, leak gate (with the stored sandbox results) | identical: 34,704 rows |
| Code, Post-Training-v1 with 4 traces per problem: finalize, leak gate | identical: 46,056 rows |
| Code, Nemotron competitive programming: select, align, clean, echo filter (with the stored feature and sandbox tables) | identical: 53,673 / 42,189 / 42,189 / 7,354 rows |
| Sandbox verification through the eval harness, 600 AM-Thinking programs | same verdict as stored for 600 of 600 |
| Audits and all-row checks on the two final sets | same numbers as before |

Not re-run: the downloads, the other two math sources and rStar-Coder end to end (same code paths
as the sources above), `analysis/code_features.py`, and the full sandbox passes (hours of CPU; near
the time limit a verdict can depend on machine load, so a rebuild may differ by a handful of rows).
