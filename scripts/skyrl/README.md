# SkyRL experiments

Launch scripts for RL runs with [SkyRL](https://github.com/skyrl-project/SkyRL). One script is one
experiment: the model, data, and every training flag. Its torchtitan commit together with the SkyRL
commit it pins reproduces the run.

SkyRL is not vendored or forked here. Each script pins a SkyRL commit (`SKYRL_COMMIT`); `lib.sh` fetches
that commit into a per-commit checkout and runs SkyRL from it. SkyRL keeps its own Python environment:
on AMD the ROCm image's system Python, on NVIDIA the environment `uv` resolves from SkyRL's lock. Neither
is torchtitan's environment.

| File | What it is |
|---|---|
| `lib.sh` | Shared setup: SkyRL checkout, platform launcher, run directory, `launch_info.txt` |
| `gsm8k_qwen3_5_2b.sh` | GRPO on GSM8K, Qwen3.5-2B, Megatron, colocated on 8 GPUs |
| `dapo_qwen3_5_2b.sh` | DAPO on DAPO-Math-17k (eval AIME 2024), Qwen3.5-2B, Megatron, colocated; checkpoints and resumes |
| `gsm8k_granite4p2_3b.sh` | GRPO on GSM8K, IBM Granite 4.2-3b, Megatron, colocated, full fine-tuning |
| `sft_granite4p2_3b.sh` | Supervised fine-tuning of Granite 4.2-3b with Megatron: Alpaca, or Tulu 3 with sequence packing |
| `sft_if_granite4p1_3b.sh` | Instruction-following SFT of Granite 4.1-3b-base, WSD schedule; helpers `make_model_dir.sh`, `build_tokenizer.py`, `finalize_export.py`, `soup.py` |

## Run on an AMD node (MI300X / MI355X)

Inside a container of the SkyRL ROCm image named in the script (`SKYRL_ROCM_IMAGE`):

```bash
git clone https://github.com/trainstation-project/torchtitan && cd torchtitan
export WANDB_API_KEY=...                 # or LOGGER=console
export SKYRL_CACHE_DIR=/mnt/shared/$USER/skyrl-cache   # persistent storage, if the container's is not
export RUN_ROOT=/mnt/shared/$USER/runs
scripts/skyrl/gsm8k_qwen3_5_2b.sh                        # full run
scripts/skyrl/gsm8k_qwen3_5_2b.sh trainer.max_training_steps=3   # quick check
```

To use only some of the GPUs, e.g. to leave two free for something else:

```bash
GPUS=0,1,2,3,4,5 scripts/skyrl/dapo_qwen3_5_2b.sh
```

On ROCm `GPUS` must be `0..N-1`: the image turns off Ray's per-process GPU masks, and SkyRL then uses
the GPU id Ray assigns as the device index.

A run that resumes (`dapo_qwen3_5_2b.sh`) picks up its latest checkpoint when launched again with the
same `RUN_NAME`, e.g. after the node is reclaimed.

Arguments after the script name are SkyRL overrides and win over the script's own. The first run
fetches SkyRL and prepares GSM8K; the model downloads into `HF_HOME`.

On a 8x MI355X node, step 1 takes about 170 s (kernel compilation), later steps about 65 s, and the mean
reward goes from about 0.35 to 0.70 in three steps.

### Granite

Granite support is not in a SkyRL release yet, so the Granite scripts pin a commit of
[trainstation-project/SkyRL](https://github.com/trainstation-project/SkyRL), branch `amd-granite`:
SkyRL PR [#2751](https://github.com/skyrl-project/SkyRL/pull/2751) (Megatron on AMD GPUs) plus
PR [#2858](https://github.com/skyrl-project/SkyRL/pull/2858) (Granite). Build on that branch to change
SkyRL's Granite code. The same ROCm image works: the Granite commit adds no dependency.

```bash
scripts/skyrl/gsm8k_granite4p2_3b.sh                      # RL: GRPO on GSM8K, 20 epochs
scripts/skyrl/sft_granite4p2_3b.sh                        # SFT on Alpaca, 300 steps
DATASET=tulu3 scripts/skyrl/sft_granite4p2_3b.sh          # SFT on Tulu 3, packed 4k-token sequences
GPUS=0,1 scripts/skyrl/sft_granite4p2_3b.sh num_steps=20  # quick check on two GPUs
```

Both train all weights (no LoRA) with Megatron TP=1, i.e. one model replica per GPU. `MODEL_NAME`
takes other Granite dense checkpoints, e.g. `ibm-granite/granite-4.1-3b`. A base checkpoint such as
`ibm-granite/granite-4.1-3b-base` ships no chat template: give it a plain-text one first with SkyRL's
`examples/train/granite/add_chat_template.py` and pass the directory it writes as `MODEL_NAME`. (Base
checkpoints ignore Granite's chat role tokens, so the instruct models' template does not work for them.)

SFT takes Hugging Face dataset names or local paths in `train_datasets`, in Alpaca columns
(`instruction`/`input`/`output`) or as a chat `messages` column. It logs the training loss every step
and the eval loss every 50 steps, and exports Hugging Face weights to `RUN_DIR/exports` at the end.

On 2x MI355X: GSM8K with `TRAIN_BATCH_SIZE=512 MINI_BATCH_SIZE=128` takes about 2.5 minutes a step, and
held-out accuracy goes from 0.745 to 0.93 in 5 steps (thinking on, 2048-token responses).

### Instruction-following SFT of Granite 4.1-3b-base

`sft_if_granite4p1_3b.sh` trains granite-4.1-3b-base, with Granite 4.2's ChatML chat template, for 2
epochs on 620,288 instruction-following (IF) examples from the private HF dataset
`trainstation-project/if-sft-v2` (trainstation-project org). We trained seeds 401, 402 and 403 and
averaged their weights. `sft_if_data.md` describes how the data was built and how to reuse it.

| Model | IFEval (prompt-strict) | IFBench (prompt-loose) |
|---|---|---|
| seed 401 / 402 / 403 | 87.7 / 86.3 / 87.3 | 46.9 / 45.3 / 45.0 |
| average of the 3 seeds | 87.4 | 46.9 |

Thinking on, mean over 5 samples per prompt, temperature 0.6, top-p 0.95, 32,768-token budget, measured
with `post_train_eval/instruction_following` (#38).

On one 8x MI355X node:

```bash
export HF_TOKEN=... WANDB_API_KEY=...   # the token must read the trainstation-project org; or LOGGER=console
export SKYRL_CACHE_DIR=/mnt/shared/$USER/skyrl-cache RUN_ROOT=/mnt/shared/$USER/runs
export MODEL_DIR=$RUN_ROOT/models/granite-4.1-3b-base-chatml
scripts/skyrl/make_model_dir.sh $MODEL_DIR
sha256sum $MODEL_DIR/SHA256SUMS         # 9427a53d0616b7671f2f3b430cb9235f33105fa8331db44eceb7d3d382cb0cd5
for s in 401 402 403; do SEED=$s scripts/skyrl/sft_if_granite4p1_3b.sh; done   # about 4.5 h each
EXP=$RUN_ROOT/sft_if_granite4p1_3b; X=exports/global_step_19384
for s in 401 402 403; do python -I scripts/skyrl/finalize_export.py $EXP/sft_if_granite4p1_3b_s$s/$X $MODEL_DIR; done
python -I scripts/skyrl/soup.py $EXP/soup_s401_s402_s403 $EXP/sft_if_granite4p1_3b_s40{1,2,3}/$X/policy
```

- `make_model_dir.sh` builds the starting checkpoint: base weights, the base tokenizer with ids
  100256/100257 renamed to `<|im_start|>`/`<|im_end|>`, and granite-4.2-3b's chat template.
- The script pins the data by revision and sha256, and SkyRL to the `amd-granite` commit plus a
  warmup-stable-decay (WSD) learning-rate schedule (`patches/skyrl_9ae53500_wsd.patch`). Its training
  arguments are those of our runs; only paths, run names and the W&B project differ.
- `finalize_export.py` puts `MODEL_DIR`'s tokenizer and template files back into an export (SkyRL
  re-saves them), after checking they are functionally identical. Our scored models went through it.
  `soup.py` averages the weights in fp32 and saves them in the input dtype.
- GPU training is not bit-exact: a rerun lands within seed noise (single seeds above), not on the exact
  numbers. Eval reruns of one checkpoint differ by up to about 1.5 points.

### What differs between AMD and NVIDIA

The training flags are the same on both. What differs is the environment and how Python is launched:

| | AMD (ROCm) | NVIDIA (CUDA) |
|---|---|---|
| Python stack | from the SkyRL ROCm image (ROCm torch, vLLM, AMD's TransformerEngine) | `uv run --isolated --extra megatron` from SkyRL's `uv.lock` |
| SkyRL | pinned checkout installed with `pip install -e --no-deps` into the image | the pinned checkout is the `uv` project |
| Environment variables | set by the image: `RAY_EXPERIMENTAL_NOSET_{HIP,CUDA}_VISIBLE_DEVICES=1`, `TENSILE_STREAMK_DYNAMIC_GRID=0`, `NCCL_LAUNCH_ORDER_IMPLICIT=1`, `FLA_TILELANG=0` | none; on Blackwell export `FLA_TILELANG=0` |
| vLLM attention | SkyRL defaults it to `TRITON_ATTN` on ROCm | vLLM's choice |
| Not supported | FP8, `weight_sync_backend=sharded_rdt`, vLLM `mp` executor with Megatron; SkyRL rejects them at startup | |

Do not use `uv run --isolated` on AMD: it resolves SkyRL's lock, which is CUDA wheels.

The image's packages come from the `uv.lock` of the SkyRL commit it was built from. Pin the same
commit, or one with the same lock: `lib.sh` warns when the checkout's `uv.lock` differs from the image's.

## Each run records where it came from

`RUN_DIR` is `$RUN_ROOT/<experiment>/<run name>` and holds the training log (`train.log`), SkyRL's logs,
eval dumps, checkpoints if enabled, and a copy of the script. `launch_info.txt` there records the
torchtitan and SkyRL commits, platform, torch and vLLM versions, and the command line. When either tree
has uncommitted changes or untracked files, the commit is marked `-dirty` and `git status` plus the diff
are saved next to it (`torchtitan.diff`, `skyrl.diff`). The W&B
run is tagged `torchtitan-<commit>` and `skyrl-<commit>`.

To reproduce a run: check out its torchtitan commit and run the same command. The script pins the SkyRL
commit.

## Developing SkyRL alongside an experiment

Point `SKYRL_DIR` at your own SkyRL checkout to run it as it is instead of the pinned commit:

```bash
SKYRL_DIR=~/code/SkyRL scripts/skyrl/gsm8k_qwen3_5_2b.sh
```

Its HEAD and any local diff are recorded in `launch_info.txt`. Push the SkyRL change, then pin its
commit in the script for runs you want to keep.

## Adding an experiment

Copy `gsm8k_qwen3_5_2b.sh` and change the model, data, and flags. To pin a commit that lives on a SkyRL fork,
set `SKYRL_REPO` before sourcing `lib.sh`, as the Granite scripts do. Keep `SKYRL_COMMIT` a full 40-character
hash. An experiment that needs a newer SkyRL pins its own commit; older scripts keep theirs, so their runs
stay reproducible.
