# Phase 3 midtraining: data and launch

Phase 3 continues the 3.5B `gpt_trainstation` model from the end of Phase 2 at 128K context on chat-format traces:
single-turn reasoning (math, code, instruction following) and agentic traces (SWE and terminal, mini-swe-agent,
Qwen4 teacher). Config: `gpt_trainstation_4b_midtrain_phase3_sft` in
`torchtitan/models/gpt_trainstation/config_registry.py`.

## Data

`data_prep_1223/sets.tsv` lists the 21 sets of the launch mix: source, pinned revision, files, copies per pass and
token limit. `data_prep_1223/build_mix.sh` downloads them from Hugging Face, tokenizes each with
`scripts/data/prepare_qwen4_sft.py` and links them into the mix folder with `make_mix.py`:

```
HF_TOKEN=... bash data_prep_1223/build_mix.sh       # download, tokenize, mix -> $TOK/mix-p3-1223c
bash data_prep_1223/build_mix.sh tokenize mix       # only the named steps
```

The settings are at the top of the script: downloads go to `$P3/raw-1223c` and tokenized sets to `$P3/tok-1223c`,
where `P3` is `/mnt/shared/charlie/phase3`; `PY` is the Python that has `transformers`, `pyarrow` and
`huggingface_hub`. The download skips a set whose `REVISION.<name>` file in the download folder matches.

### Where the traces come from

No selection, filter or prompt is applied here. The traces are built once, outside this repository, and published
(private) with the code that built them, the rules and the row counts of every rule:

- [trainstation-project/phase3-single-turn-traces](https://huggingface.co/datasets/trainstation-project/phase3-single-turn-traces)
  (a5fbd08d): `nemotron_math_v4`, `omr`, `ocr2`, `rstar_seed` and `if_sft_v2`. Its card has the filters of the
  mid-train data plan, the think split (an rStar response with more than one `</think>` is dropped), the prompt
  text added, the OCR2 question join, the dedup between sets, the rows of if-sft-v2 dropped because an assistant
  turn names ChatGPT, OpenAI, a GPT model or DeepSeek or speaks as a model of another lab, and the `weight` 0 on
  the context turns of if-sft-v2.
- [trainstation-project/phase3-agentic-traces](https://huggingface.co/datasets/trainstation-project/phase3-agentic-traces)
  (689e8d88): the 6 SWE, 6 terminal and 2 RTS sets, one row per rollout. Its card has the tag drops, the identity
  and verifier-access rules, the rollouts dropped for a stray `</thinking>`, `</function>` or `</parameter>` in the
  assistant's text, and the `weight` 0 on the assistant turns the terminal harness rejected.
- `math_k4` and `code_pool4` are `shuo-yuan/granite-sft-math-speciale-k4` and `shuo-yuan/granite-sft-code-pool4`,
  tokenized as published.

### Tokenization

`prepare_qwen4_sft.py` renders a row in Qwen4's chat format and puts the loss on what the assistant generates. The
tokenizer is kimi-k3-d1 with digit splitting plus Qwen4's control tokens (`<|im_start|>` 162485, `<|im_end|>`
162486, `<think>` 162487, `</think>` 162488, `<tool_call>` 162489, `</tool_call>` 162490).

- `--max-tokens`: 32,768 for `nemotron_math_v4`, `omr` and `ocr2` ("up to 32k tok" in the data plan), the 131,072
  training context for the others. Longer rows are dropped.
- An assistant message with `weight` 0 stays in the context and gets no loss. The traces carry it on the rejected
  turns of the terminal sets and on every assistant turn but the last of an `if_sft_v2` row (its multi-turn
  conversations are stored as one row per trained turn).
- Rows with no reasoning in any assistant turn of a thinking-on row, and rows whose text contains one of the
  control strings above, are dropped.
- Eval rows go to each set's `eval/` and are not read by the training loader. The split is by prompt: 0.2% of the
  prompts of a single-turn set, 1% of an agentic set.

### The mix

One pass has the single-turn sets once and each agentic set twice: 28,463,356,191 tokens, 3,878 steps of 7,340,032
tokens. Training does 2 passes, so `--training.steps 7756`.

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
| rts-resolved | 2 | 14,863 | 269,797,398 | 154,512,301 | 539,594,796 |
| rts-good | 2 | 44,216 | 1,139,784,793 | 687,481,710 | 2,279,569,586 |

## Training

`midtrain_phase3.sh` launches one node or several (`NNODES` and `NGPU`; its header has the usage).
`BalancedPackedSFTDataLoader` reads `<mix>/train/*.parquet` and packs one 128K row per GPU and micro-batch; 56 rows
(7,340,032 tokens) a step, as in pretraining. The loader's window (`--dataloader.window_steps`, default 0) is the
micro-batches of one step (7 on 8 GPUs, 2 on 28), so cost balancing only moves rows between the GPUs of a step. A
relaunch with the same `--dump_folder` resumes from the newest checkpoint, data loader included.

The script saves a full checkpoint every 50 steps and keeps the latest 3. The config also keeps the checkpoint of
every 700th step (700, 1400, ..., 7700: 11 over the run) for downstream evaluation: `checkpoint.purge_exempt`
exempts those steps from the purge.
