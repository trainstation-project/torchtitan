# TunableOp GEMM results for Phase 1 on MI355X

TunableOp picks a GEMM kernel per shape by timing hipBLASLt and rocBLAS solutions. These files hold the picks for the
Phase 1 model (`gpt_trainstation_4b_midtrain_32k*`, 32K context) on MI355X with the venv the runs used
(PyTorch 2.16.0.dev, HIP 7.15, hipBLASLt 100401; each file starts with these as `Validator` lines, and TunableOp
ignores a file whose validators do not match the running versions).

| File | Micro-batch per GPU | Measured |
|---|---|---|
| `results_mi355x_4x32k.csv` | 4 x 32K tokens (the config's default; 8 GPUs, no gradient accumulation) | 8-GPU A/B: +2.9% tokens/s |
| `results_mi355x_1x32k.csv` | 1 x 32K tokens (`--training.num_tokens_per_microbatch_per_dp_rank 32768`, e.g. 32 GPUs with 7 accumulation steps) | 32-GPU paired test: +2.4% step time |

`midtrain_phase1.sh` uses them by default: the 1x32K file when the run passes
`--training.num_tokens_per_microbatch_per_dp_rank 32768`, else the 4x32K file (`TUNABLEOP_RESULTS=<file>` picks
another, `TUNABLEOP_RESULTS=none` turns TunableOp off). It copies the file to a private directory per run (one `results<device>.csv` per local GPU) and sets
`PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=<dir>/results%d.csv`, so runs never
write to the shared copy. Multi-node launches set the same variables on every node with a node-local copy.

GEMM selection changes kernel choice only: same bf16 inputs and outputs, fp32 accumulation.

## Tuning other shapes

1. Record the run's GEMMs: train 2 steps with `PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0
   PYTORCH_TUNABLEOP_RECORD_UNTUNED=1 PYTORCH_TUNABLEOP_UNTUNED_FILENAME=<dir>/untuned.csv` (writes
   `untuned<device>.csv`).
2. On an idle 8-GPU node: `python scripts/gpt_trainstation/tunableop/tune_offline.py '<dir>/untuned*.csv' <out>`. It
   spreads the shapes over the GPUs and writes `<out>/results0..7.csv` (15 shapes took ~18 minutes; the lm_head shapes
   with K = 162,816 are the slowest).
3. Train with `TUNABLEOP_RESULTS=<out>/results0.csv`.
