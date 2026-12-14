# Granite 4.1 3B base SFT on TorchTitan's native Granite model

The team's single-domain SFT recipes for `ibm-granite/granite-4.1-3b-base` (math, code, instruction
following), moved onto one trainer: TorchTitan with the native Granite model (`torchtitan/models/granite`,
#36) and its fast path for 8x MI355X. The data, starting checkpoints, hyperparameters and eval protocols are
those of the original recipes; only the trainer changes.

On top of them, one run on the three domains together (`mix-tt`), released as
[trainstation-project/granite-4.1-3b-base-maths_code_if-11.1B](https://huggingface.co/trainstation-project/granite-4.1-3b-base-maths_code_if-11.1B):
see [Three-domain run](#three-domain-run-mix-tt), and [TOKENIZER.md](TOKENIZER.md) for exactly what was done
to the tokenizer and the chat format.

`repro.sh` reruns each run with the commands and settings we used.

## Results

Mean over 5 samples per problem (10 where marked), with the eval harnesses in `post_train_eval/`.

| Run | Recipe it reproduces | Metric | Reference | This trainer |
|---|---|---|---|---|
| `math-tt` | `scripts/granite_reasoning_sft` (transformers backend) | AIME 2025 / 2026 pass@1, step 1,600 | 49.3 / 44.0 | 44.0 / 48.0 |
| | | step 3,200 | 55.3 / 53.3 | 51.3 / 57.3 |
| | | step 4,800 | 62.7 / 62.7 | 58.7 / 63.3 (10 samples: 58.0 / 64.0 and 59.3 / 62.7) |
| | | held-out loss, step 4,800 | 0.5750 | 0.5748 |
| `code-tt` | same | LiveCodeBench v6 pass@1, step 1,600 | 33.7 | 35.4 |
| | | step 3,200 | 37.1 | 37.3 |
| | | step 4,800 | 39.4 | 38.9 (10 samples: 38.8 and 38.9) |
| | | held-out loss, step 4,800 | 0.5168 | 0.5163 |
| `if-s401` | `scripts/skyrl/sft_if_granite4p1_3b.sh` (SkyRL + Megatron), seed 401 | IFEval prompt-strict | 87.7 (seeds 401-403: 86.3 to 87.7) | 87.1 |
| | | IFBench prompt-loose | 46.9 (seeds 401-403: 45.0 to 46.9) | 45.8 |
| | | held-out loss, end | 1.2400 | 1.2399 |

AIME has 30 problems per year: the spread between sample sets of one checkpoint is 5 to 8 points, so the
held-out losses are the tighter comparison. The reference held-out losses and the LiveCodeBench number at
step 4,800 are from the reference runs' logs; the other reference numbers are in those folders' READMEs.

## Reproduce

On one 8x MI355X node, in the image `public.ecr.aws/c0j9y8m2/skyrl-test:megatron-rocm-cda222a1` (Ubuntu
22.04, vLLM 0.33.0), from a plain shell of the image:

```bash
export SFT_ROOT=/mnt/shared/$USER/sft-repro   # persistent: runs, logs, data, the Python environment
export HF_TOKEN=...                           # must read shuo-yuan/granite-sft-* and trainstation-project/if-sft-v2
S=scripts/granite_sft_tt
bash $S/repro.sh setup                        # environment, starting checkpoints, data, eval harnesses
SRC=<Primus-Turbo checkout> SDK=<ROCm devel packages> bash $S/build_hipkittens.sh   # fast attention, see below
nohup bash $S/repro.sh math &                 # 4,800 steps: about 8.5 h of training plus three evals
nohup bash $S/repro.sh code &                 # the same on another node
nohup bash $S/repro.sh if &                   # 19,384 steps: about 2.5 h of training, then the evals
bash $S/repro.sh mix-data                     # once: math and code in the Granite 4.2 chat format
nohup bash $S/repro.sh mix &                  # 10,582 steps: about 18 h of training plus five rounds of evals
bash $S/repro.sh results
```

Each run takes all 8 GPUs, so the runs go one after the other on one node or on several nodes that
share `$SFT_ROOT`. Everything a run needs to continue is under `$SFT_ROOT/runs/<run>`; after a crash or a
node preemption the same command resumes from the newest checkpoint (model, optimizer, LR schedule and data
position). On a preemptible node, put the command in `<queue dir>/pending/<name>.sh` and make
`queue.sh <queue dir>` the Job's command.

## What each run is

| | Math (`math-tt`) | Code (`code-tt`) | Instruction following (`if-s401`) |
|---|---|---|---|
| Config (`granite_tt/config_registry.py`) | `granite_3b_reasoning_sft` | `granite_3b_reasoning_sft` | `granite_3b_if_sft` |
| Driver | `drive_reasoning.sh`, `DOMAIN=math` | `drive_reasoning.sh`, `DOMAIN=code` | `drive_if.sh`, `SEEDS=401` |
| Data | `shuo-yuan/granite-sft-math-speciale-k4` @ `8be7589b` | `shuo-yuan/granite-sft-code-pool4` @ `cc0423e3` | `trainstation-project/if-sft-v2` @ `db3d5cc8`, `pretokenized/` |
| Rows / tokens | 143,761 / 1.68B | 212,118 / 1.64B | 620,288 / 0.515B |
| Starting folder | `work/assets/granite-4.1-3b-base` | same | `work/models/granite-4.1-3b-base-chatml` |
| Chat format | Granite 4.1 role tokens, BOS (see below) | same | Granite 4.2 ChatML, no BOS (see below) |
| Batch | 1,048,576 tokens per step: 4 rows of 32,768 per GPU, first-fit packed | same | 64 documents per step (about 53K tokens), dealt to the GPUs by length |
| Steps | 4,800 (5.03B tokens, 3 passes) | 4,800 (5.03B tokens, 3.1 passes) | 19,384 (2 epochs) |
| Optimizer | AdamW, betas 0.9 / 0.95, eps 1e-8, weight decay 0.01 | same | AdamW, betas 0.9 / 0.999, eps 1e-8, weight decay 0.01 except on norms and biases |
| Learning rate | 1e-5, 60 warmup steps, cosine to 1e-6 | same | 1e-5, 588 warmup steps, constant, linear to 0 over the last 20% |
| Gradient clipping | global norm 1.0 | same | same |
| Loss | last assistant turn (reasoning and answer) | same | `loss_mask` of the data: the trained assistant turn |
| Precision | bf16 autocast, fp32 weights | same | same |
| Attention, compile | HipKittens, `torch.compile` (`FAST=1`) | same | stock attention, no compile (`FAST=0`: the documents are short and the batch size changes every step) |
| Evals | AIME 2025 / 2026 at steps 1,600 / 3,200 / 4,800 | LiveCodeBench v6 at the same steps | IFEval and IFBench at the end |
| Eval setting | context 131,072, no output cap, T 1.0, top-p 0.95 | same | thinking on, 32,768-token budget, T 0.6, top-p 0.95 |
| Our run | 3 segments (pauses at 1,600 and 3,200 for the evals) and one restart from a checkpoint inside the first | 3 segments | uninterrupted |

All weights are trained (no adapters); the token embedding stays tied to the output head, as in the base
model. Code revision of our runs: this folder on top of `main` @ `dcad0bc` merged with #36, #40 (which
contains #39), #38 and #37.

## Three-domain run (`mix-tt`)

Math, code and instruction following in one run (config `granite_3b_mix_sft`, driver `drive_mix.sh`), with
the batch, learning rate and schedule of the math/code recipe and every domain in the Granite 4.2 chat format.

| Step | AIME 2025 | AIME 2026 | LiveCodeBench v6 | IFEval prompt-strict | IFBench prompt-loose |
|---|---|---|---|---|---|
| 2,000 | 42.0 | 41.3 | 32.1 | 76.1 | 38.7 |
| 4,000 | 51.3 | 56.0 | 35.7 | 80.2 | 40.8 |
| 6,000 | 58.7 | 58.0 | 37.1 | 80.9 | 42.1 |
| 8,000 | 64.0 | 61.3 | 37.7 | 82.9 | 43.1 |
| 10,582 (released) | 60.7 | 66.7 | 39.4 | 83.5 | 42.2 |
| single-domain runs above | 58.7 | 63.3 | 38.9 | 87.1 | 45.8 |
| `if-mixrecipe`: IF alone under this recipe, 982 steps | | | | 82.9 | 42.0 |

Five samples per problem, same eval settings as the single-domain runs. Held-out loss at step 10,400: math
0.5714, code 0.5110, IF 0.8887 (4 validation steps per domain; the IF number is not computed like `if-s401`'s,
which scores the whole holdout 64 documents at a time).

Math and code match their single-domain runs. Instruction following is 3 to 4 points lower, and the control
run `if-mixrecipe` lands in the same place with the IF data alone: the difference comes with the recipe (about
20 times fewer optimizer steps for the same IF tokens), not with the mixing. In about 2% of IFBench samples of
the final model the reasoning runs very long and the answer starts with stray `</think>` tokens
(`gen_stats.py`, `garble_why.py`).

| | |
|---|---|
| Starting folder | `work/models/granite-4.1-3b-base-chatml` (the instruction-following run's, see below) |
| Data | the three sets above. Math and code are re-rendered from their `messages` with the Granite 4.2 chat template into pretokenized rows (`repro.sh mix-data`: `build_render42.py`, checked against `env/data42.sha256`); the IF data already has this format |
| Rows / tokens after rendering | math 143,756 / 1.681B (5 rows over 32,768 tokens dropped), code 212,118 / 1.644B, IF 620,288 / 0.515B |
| Tokens trained on per domain | what its own run used: math 5.03B (3.0 passes), code 5.03B (3.1), IF 1.03B (2.0): 45.4% / 45.4% / 9.3% of 11.10B |
| Mixing | every document is drawn at random from the three domains, with weights that give those token shares over the run, then first-fit packed into rows of 32,768 tokens; no curriculum |
| Batch | 1,048,576 tokens per step: 4 rows of 32,768 on each of 8 GPUs |
| Steps | 10,582 |
| Optimizer | AdamW, betas 0.9 / 0.95, eps 1e-8, weight decay 0.01 |
| Learning rate | 1e-5, 60 warmup steps, cosine to 1e-6 at the last step |
| Gradient clipping | global norm 1.0 |
| Loss | the last assistant turn: reasoning, answer and the closing `<\|im_end\|>` (the `loss_mask` of `render42.py`) |
| Precision | bf16 autocast, fp32 weights; the export is bf16 |
| Attention, compile | HipKittens, `torch.compile` (`FAST=1`) |
| Validation | held-out loss per domain every 200 steps (`DomainValidator`) |
| Our run | about 18 h on one node, in three segments (pauses at steps 3,600 and 7,200, no other restart). Steps 2,000 to 8,000 were exported from the running checkpoints by `eval_feeder.sh` and all evals ran on a second node (`runs/mix-tt/EVAL_ELSEWHERE`). `repro.sh mix` gets the same checkpoints on one node by pausing every 2,000 steps for the evals |

## Starting checkpoints, tokenizers and chat formats

Both starting folders hold the unchanged weights of `ibm-granite/granite-4.1-3b-base` @ `dacb9cb9`.
`prepare_assets.sh` builds them.

- **Math and code: `work/assets/granite-4.1-3b-base`.** The base model's own tokenizer files, unchanged, plus
  the training chat template of `scripts/granite_reasoning_sft/chat_template.jinja`
  (`<|start_of_role|>user<|end_of_role|>...<|end_of_text|>` turns, reasoning in `<think>...</think>`, BOS
  `<|end_of_text|>` added by the tokenizer). The export writes a serving template that emits the BOS itself
  (`export_native.py --template serving`, the template of `scripts/granite_reasoning_sft/export_hf.py`).
- **Instruction following: `work/models/granite-4.1-3b-base-chatml`**, built by `scripts/skyrl/make_model_dir.sh`
  (#37). The base tokenizer with two special tokens renamed and nothing else changed: id 100256 `<|pad|>` is
  `<|im_start|>`, id 100257 `<|end_of_text|>` is `<|im_end|>` (also EOS, BOS and padding; no BOS is added).
  `chat_template.jinja` and `granite_thinking_parser.py` are those of `ibm-granite/granite-4.2-3b` @ `4e9c275e`.
  The folder's `SHA256SUMS` hashes to `9427a53d0616b7671f2f3b430cb9235f33105fa8331db44eceb7d3d382cb0cd5`, and
  `scripts/skyrl/build_tokenizer.py` says why Granite 4.2's own `tokenizer.json` is not used (its pre-tokenizer
  differs). The export copies these files unchanged (`--template keep`, then `scripts/skyrl/finalize_export.py`).
  The three-domain run starts from this folder too; [TOKENIZER.md](TOKENIZER.md) has the file-by-file changes,
  the rendered row format, the special tokens that occur in training, and the differences from Granite 4.2's
  own tokenizer.

## Environment

- **Python.** `env/setup_env.sh` builds a clean venv from `env/requirements.lock.txt`: torch
  `2.16.0.dev20261109+rocm10.0` with its own ROCm 10.0 wheels, transformers 5.22.2, datasets 4.7.0, grain
  0.2.18. `env.sh` puts it on `PATH` and this checkout on `PYTHONPATH`; nothing is installed into the image's
  Python, which keeps serving vLLM for the evals.
- **HipKittens attention** (math and code). `torchtitan/models/common/hipkittens_attn.py` (#36) loads
  Primus-Turbo's extension from `HIPKITTENS_LIB`. Ours was built with `build_hipkittens.sh` from
  [AMD-AGI/Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo) @ `b3d94ab5` (submodules
  `composable_kernel` @ `78ae3835`, `hipkittens` @ `a288366e`) for `gfx950`, against `rocm-sdk-devel` 10.0.0
  and `flydsl` 0.5.5 installed with `pip install --target`. That checkout had a local change to `setup.py`
  that is not in this repo, so this step is not yet reproducible from public sources alone; `FAST=0` trains
  with stock attention and needs no library.
- **Data files.** `prepare_assets.sh` checks every training file against `env/data.sha256` and the IF files
  against the hashes of `scripts/skyrl/sft_if_data.md`.

## What "the same run" means here

The data order is fixed by the configs' seeds and the settings above, and a resume restores the full training
state, so a rerun trains on the same batches with the same schedule. It is not bit-for-bit deterministic
(`torch.compile`, bf16, GPU kernels without a deterministic mode), and sampling at eval time has its own
spread. We have not run any of these twice; against the reference trainers the final held-out losses agree
to within 0.0005 (table above), and the scores differ by the sample spread.

## Files

| File | Purpose |
|---|---|
| `repro.sh` | setup, the runs as we launched them, and a results listing |
| `granite_tt/config_registry.py` | the configs (`--module granite_tt`) |
| `granite_tt/validate.py` | `DomainValidator`: held-out loss per domain |
| `granite_tt/data.py` | `DocBatchSFTDataLoader`: a fixed number of documents per step (the SkyRL batch definition), resumable |
| `env.sh`, `env/` | environment of the trainer: venv setup, pinned versions, data checksums |
| `prepare_assets.sh` | starting checkpoints and data |
| `build_hipkittens.sh` | build the HipKittens attention library for this image |
| `run.sh`, `tt_train.py`, `stop.sh` | one training segment (`torchtitan.train` plus `SFT_STOP_AT_STEP`); stop a run |
| `export_native.py` | TorchTitan checkpoint -> HF folder (bf16, base-model tensor names) |
| `drive_reasoning.sh` | math / code: train, and every 1,600 steps export and evaluate |
| `drive_if.sh` | IF: train each seed, export, average the weights if there are several, IFEval and IFBench |
| `drive_mix.sh` | three domains: train, export, evaluate all five benchmarks at the chosen steps |
| `render42.py`, `build_render42.py`, `check_render42.py` | render `messages` rows in the Granite 4.2 chat format to `input_ids` / `loss_mask`; check against the IF data |
| `TOKENIZER.md`, `check_tokenizer.py`, `count_special.py` | the tokenizer of the Granite 4.2-format runs; compare it with another tokenizer; count special tokens in training files |
| `eval_if.sh` | IFEval and IFBench of HF model folders |
| `eval_feeder.sh` | export and queue evals for a second node while training goes on |
| `gen_stats.py`, `garble_why.py` | length statistics and corrupted-sample causes of an IF eval run |
| `queue.sh`, `ensure_queue.sh`, `ensure_driver.sh` | run queue items in order on a preemptible node; restart helpers for a dev pod |
| `check_data.py`, `check_chat.py`, `check_mix.py`, `cmp_export.py` | CPU checks of the data paths and of an export |
| `cmp_if_curve.py`, `score_holdout.py`, `cmp_scores.py`, `eta.py` | compare a loss curve with a SkyRL log; score a holdout with plain transformers; progress |

`scripts/granite_reasoning_sft/eval_ckpt.sh` gains `SEED` (a second sample set of a step, as a tagged eval) and,
like `eval_if.sh`, skips a run that has the file `EVAL_ELSEWHERE` unless it runs on the eval node.
