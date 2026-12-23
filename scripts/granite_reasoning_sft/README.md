# Math and code SFT of Granite 4.1 3B base, with the data pipeline

Full fine-tune of `ibm-granite/granite-4.1-3b-base` on reasoning traces, one domain at a time, to
see how far mid-training SFT alone gets on AIME 2025 / 2026 and LiveCodeBench v6. Everything needed
to reproduce the two best runs is here: the launch script, the trainer glue, and the scripts that
build the training sets from public datasets.

| Domain | Data | Pass 1 | Pass 2 | Pass 3 | Granite 4.2 3B |
|---|---|---|---|---|---|
| Math: AIME 2025 / 2026, pass@1 | 143,761 rows, 1.68B tokens | 49.3 / 44.0 | 55.3 / 53.3 | 62.7 / 62.7 | 80.7 / 78.0 |
| Code: LiveCodeBench v6, pass@1 | 212,118 rows, 1.64B tokens | 33.7 | 37.1 | pending | 59.5 |

Base model without SFT: 0 on AIME, 18.9 on LiveCodeBench (completion prompt). pass@1 is the mean
of 5 samples per problem; the std over the 5 runs is 5 to 8 points on AIME and 2 on LiveCodeBench,
and there is one training seed, so expect a rerun to land in that range, not on the same number.

## Run it

```bash
cd scripts/granite_reasoning_sft
export SFT_WORK=/path/with/space      # datasets, checkpoints, logs (default: ./work)
export SFT_PYTHON=python3             # torch, this repo's requirements, transformers, pyarrow
./setup.sh                            # base model files, eval harness, leak-gate rules
nohup ./sft.sh math > math.log 2>&1 &     # or: code
```

`sft.sh` downloads the prepared set (Hugging Face dataset, see below), trains 4,800 steps and
runs the reference eval after every 1,600 steps (`../../post_train_eval/reasoning`). Rerunning the
same command resumes from the newest checkpoint. Results are in
`$SFT_WORK/runs/<run>/eval/step-*/<benchmark>/summary.json`.

Needs 8 GPUs with about 100 GB each (measured on 8x AMD MI355X, vLLM ROCm image: 15 s per step,
about 20 h of training and 1 h per eval).

## Hyperparameters (the same for both domains)

| | Value | Why |
|---|---|---|
| Peak LR | 1e-5, 60 warmup steps, cosine to 0.1x | 1e-5, 2e-5 and 4e-5 gave the same AIME score at 1.4 passes; kept the lowest |
| Batch | 32 rows x 32,768 tokens = 1,048,576 tokens per step | the largest that fits 8 GPUs (4 packed rows per GPU) |
| Steps | 4,800 = 5.03B tokens = 3 passes | passes were the lever: math 46.7 -> 54.3 -> 62.7 (mean of both years), no plateau yet |
| Optimizer | AdamW, betas 0.9 / 0.95, weight decay 0.01, grad clip 1.0 | defaults, not tuned |
| Loss | assistant turn only (reasoning and answer) | the prompt is the eval prompt |
| Eval | 131,072 context, no max_tokens, T 1.0, top-p 0.95, 5 samples, truncated = wrong | reference setting of the eval harness |

## Data

| Domain | Prepared set | Built by |
|---|---|---|
| Math | `shuo-yuan/granite-sft-math-speciale-k4` (2.5 GB) | `./prepare_data.sh math` |
| Code | `shuo-yuan/granite-sft-code-pool4` (2.6 GB) | `./prepare_data.sh code` |

The prepared sets are private Hugging Face datasets for now (`export HF_TOKEN=...` with read
access). `prepare_data.sh` rebuilds them from the public sources; [DATA.md](DATA.md) lists every
source, every filter with its row counts, and the decontamination checks. Nothing is generated:
every row is an existing public trace, selected, verified and re-rendered with the eval prompt.

## Files

| File | Role |
|---|---|
| `sft.sh`, `prepare_data.sh`, `setup.sh` | entry points |
| `env.sh`, `paths.py` | locations (`SFT_WORK`, `HF_HOME`, `SFT_EVAL_DIR`, `SFT_PYTHON`, `SFT_EVAL_PYTHON`) |
| `run_alt.sh` | driver: train a segment, evaluate, repeat; resumable |
| `run_sft.sh`, `tt_train.py`, `granite_sft/` | one training segment: torchtitan with the transformers modeling backend, config `granite41_3b_math_v4` |
| `eval_ckpt.sh`, `export_hf.py`, `log_eval_wandb.py` | export a checkpoint to Hugging Face format, serve it with vLLM, run the eval, log to wandb |
| `chat_template.jinja` | training chat template (the base model has none): Granite role markers, reasoning in `<think>` |
| `download_more.py` | downloads of the source datasets |
| `prepare_more_math.py`, `align_math.py`, `clean_math.py`, `build_math.sh` | math: select, align, clean |
| `prepare_more_code.py`, `verify_more_code.py`, `clean_code.py`, `clean_echo_code.py`, `build_code.sh` | code: collect, run in the sandbox, finalize |
| `select_code_lcb.py`, `align_code_stdin.py`, `analysis/code_features.py`, `analysis/verify_code*.py` | older chain for Nemotron competitive programming (2% of the code set) |
| `mix_data.py` | pool sets by problem, cap traces per problem, shuffle |
| `analysis/leak_*.py`, `analysis/check_math_eval.py` | leak gate, overlap audits against the benchmarks, all-row format check of a math set |

`download_more.py` and the two `prepare_more_*.py` also carry adapters for the other datasets
that were tried one at a time and did not make the final sets.

## Notes

- `tt_train.py` works around four issues of running torchtitan's transformers backend on the vLLM
  ROCm image (torch build, Granite logits scaling, RoPE buffers, FSDP mesh); its docstring explains
  each one. They are harmless elsewhere but may be unnecessary.
- `granite_sft/` goes through the Hugging Face model class. The native Granite model on the
  `granite-128k-sft` branch is a separate path.
- Paths: nothing is written outside `$SFT_WORK`, `$HF_HOME` and `/tmp` (sandbox).
