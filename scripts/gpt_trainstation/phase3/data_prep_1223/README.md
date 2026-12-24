# data_prep_1223: the Phase 3 launch mix

These scripts build the data folder the Phase 3 launch reads (`$TOK/mix-p3-1223c/train/*.parquet`): they download
the traces of every set from Hugging Face at pinned revisions, tokenize each set with
`scripts/data/prepare_qwen4_sft.py` and link the sets into the mix. `sets.tsv` lists every set: its source,
revision, files, copies per pass and tokenizer options.

```
cd /mnt/shared/charlie/phase3/<checkout>/scripts/gpt_trainstation/phase3/data_prep_1223
HF_TOKEN=... bash build_all.sh       # download.sh, tokenize.sh, mix.sh -> $TOK/mix-p3-1223c
```

Defaults are in `common.sh`: downloads go to `$P3/raw-1223c` and tokenized sets to `$P3/tok-1223c`, where `P3` is
`/mnt/shared/charlie/phase3`; `PY` is the Python that has `transformers`, `pyarrow` and `huggingface_hub`.

| file | what it does |
|---|---|
| `sets.tsv` | one row per set: name, kind (single or agentic), copies per pass, repo, revision, files, max tokens, tokenizer options |
| `common.sh` | paths, the tokenizer and the `sets <kind>` reader |
| `download.sh` | downloads each set's files at its revision into `$RAW/<repository name>`; skips a set whose `REVISION.<name>` file matches |
| `tokenize.sh` | `scripts/data/prepare_qwen4_sft.py` per set into `$TOK/<name>` |
| `mix.sh` | links the sets into `$TOK/mix-p3-1223c` (`../make_mix.py`), prints tokens per pass and steps |
| `build_all.sh` | runs the three steps |

## Where the traces come from

No selection, filter or prompt is applied here. The traces are built once, outside this repository, and published
with the code that built them, the rules and the row counts of every rule:

- [trainstation-project/phase3-single-turn-traces](https://huggingface.co/datasets/trainstation-project/phase3-single-turn-traces)
  (21fa11c5): `nemotron_math_v4`, `omr`, `ocr2`, `rstar_seed` and `if_sft_v2`. Its card has the filters of the
  mid-train data plan, the think split, the prompt text added, the OCR2 question join, the dedup between sets and
  the rows of if-sft-v2 dropped because the assistant speaks as a model of another lab.
- [trainstation-project/phase3-agentic-traces](https://huggingface.co/datasets/trainstation-project/phase3-agentic-traces)
  (e9dfcd09): the 6 SWE, 6 terminal and 2 RTS sets, one row per rollout. Its card has the tag drops, the identity
  and verifier-access rules, and the `weight` 0 on the assistant turns the terminal harness rejected.
- `math_k4` and `code_pool4` are `shuo-yuan/granite-sft-math-speciale-k4` and `shuo-yuan/granite-sft-code-pool4`,
  tokenized as published.

Both datasets are private; `download.sh` needs an `HF_TOKEN` that can read them.

## Tokenization

`prepare_qwen4_sft.py` renders a row in Qwen4's chat format on the kimi-k3-d1-qwen4 tokenizer and puts the loss on
what the assistant generates. Per set (`sets.tsv`):

- `--max-tokens`: 32,768 for `nemotron_math_v4`, `omr` and `ocr2` ("up to 32k tok" in the data plan), the 131,072
  training context for the others. Longer rows are dropped.
- `--loss-on-last-turn-only` for `if_sft_v2`: its multi-turn conversations are stored as one row per trained turn.
- An assistant message with `weight` 0 (the rejected turns of the terminal sets) stays in the context and gets no
  loss. No option is needed for it.
- Rows with no reasoning in any assistant turn of a thinking-on row, and rows whose text contains a chat-template
  control string, are dropped.
- Eval rows go to each set's `eval/` and are not read by the training loader. The split is by prompt: 0.2% of the
  prompts of a single-turn set, 1% of an agentic set.

## The mix

One pass has the single-turn sets once and each agentic set twice: 28,524,186,537 tokens, 3,886 steps of 7,340,032
tokens. Training does 2 passes, so `--training.steps 7772`.

| set | copies | train rows | tokens | supervised tokens | tokens per pass |
|---|---|---|---|---|---|
| math_k4 | 1 | 143,472 | 1,749,939,351 | 1,734,449,677 | 1,749,939,351 |
| code_pool4 | 1 | 211,694 | 1,662,826,446 | 1,560,918,597 | 1,662,826,446 |
| nemotron_math_v4 | 1 | 244,045 | 1,812,864,837 | 1,785,966,401 | 1,812,864,837 |
| omr | 1 | 116,492 | 1,184,187,011 | 1,171,819,538 | 1,184,187,011 |
| ocr2 | 1 | 371,747 | 2,807,112,837 | 2,580,599,035 | 2,807,112,837 |
| rstar_seed | 1 | 103,859 | 963,191,517 | 899,112,515 | 963,191,517 |
| if_sft_v2 | 1 | 618,667 | 517,067,344 | 371,822,467 | 517,067,344 |
| swe-scale-swe | 2 | 61,130 | 1,380,284,079 | 665,899,273 | 2,760,568,158 |
| swe-rebench-v2.1 | 2 | 75,053 | 1,941,811,468 | 960,313,665 | 3,883,622,936 |
| swe-openswe | 2 | 55,373 | 1,717,567,844 | 841,296,203 | 3,435,135,688 |
| swe-openswe-goldeval | 2 | 6,482 | 164,726,855 | 77,203,610 | 329,453,710 |
| swe-v2-extra-py | 2 | 5,947 | 220,513,310 | 118,075,802 | 441,026,620 |
| swe-mimo-code | 2 | 5,510 | 178,942,020 | 87,899,080 | 357,884,040 |
| term-tmax | 2 | 49,613 | 556,646,651 | 302,596,879 | 1,113,293,302 |
| term-calibforge | 2 | 18,393 | 447,921,838 | 237,489,489 | 895,843,676 |
| term-facet | 2 | 23,214 | 473,559,837 | 165,309,822 | 947,119,674 |
| term-termigen | 2 | 12,777 | 165,929,337 | 77,140,426 | 331,858,674 |
| term-terminaltraj | 2 | 6,605 | 68,506,133 | 30,765,551 | 137,012,266 |
| term-terminal-lego | 2 | 24,825 | 157,091,861 | 76,250,124 | 314,183,722 |
| rts-resolved | 2 | 15,139 | 275,783,364 | 157,950,101 | 551,566,728 |
| rts-good | 2 | 45,079 | 1,164,214,000 | 702,540,052 | 2,328,428,000 |

The quarter points of the run, rounded to the checkpoint interval of 50 (the end of pass 1 rounded down), are steps
1950, 3850 and 5850.
