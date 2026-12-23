# Launching the real Phase 3 run (4 nodes x 7 MI355X)

Launch after Phase 2 (`p2-28gpu-2t-phase2-1222-bw4b`, 6,812 steps) has written its final checkpoint. Phase 2 runs
with `--checkpoint.no-last-save-model-only`, so `step-6812` is a full checkpoint (model and AdamW).

## Inputs

| what | value |
|---|---|
| code | a checkout of this branch on shared storage, e.g. `git -C <repo> worktree add /mnt/shared/charlie/phase3/tt-phase3-<sha> <sha>` (do not edit it while the run uses it) |
| CKPT | `/mnt/shared/ziming/runs/phase1-4node/p2-28gpu-2t-phase2-1222-bw4b/dump/checkpoint/step-6812` (check `.metadata` exists) |
| DATA | `/mnt/shared/charlie/phase3/tok-1223/mix-p3-1223-keepupstream`, built by `data_prep_1223/build_all.sh` (its README documents every filter with its counts; Charlie, 12/23: keep the upstream_fetch rollouts) |
| STEPS | 7774 for that mix (two passes; the LR decays linearly over `--training.steps`, so it must match the mix) |
| nodes | the 4 holder pods of the Phase 2 run (Job `gpu32-tt-holder-*`), node rank = `JOB_COMPLETION_INDEX` |
| GPUs | torchrun `--nproc_per_node 7` uses GPUs 0-6 of each node; HSDP replicate 4 (one per node) x shard 7 (inside a node) |
| W&B | project `main-runs`, `WANDB_ID=p3-28gpu-phase3-<date>`, group `phase3` |

The variant without the `upstream_fetch` rollouts is `tok-1223/mix-p3-1223` (STEPS 7290); it is not the launch mix.

## Start (in every holder pod, node 0 first or all at once)

```
RUN=p3-28gpu-phase3-1223a MASTER=<node 0 host IP> PORT=29840 \
CODE=/mnt/shared/charlie/phase3/tt-phase3-<sha> \
CKPT=/mnt/shared/ziming/runs/phase1-4node/p2-28gpu-2t-phase2-1222-bw4b/dump/checkpoint/step-6812 \
DATA=/mnt/shared/charlie/phase3/tok-1223/mix-p3-1223-keepupstream STEPS=7774 WANDB_ID=p3-28gpu-phase3-1223a \
nohup bash $CODE/scripts/gpt_trainstation/phase3/node/tt_run_phase3.sh &
```

Logs: `/mnt/shared/charlie/phase3/runs/$RUN/logs/node<k>.log` (rank 0 of each node only). Checkpoints:
`runs/$RUN/dump/checkpoint/step-N` every 50 steps, latest 3 kept, written asynchronously; the last step's save is
full (`--checkpoint.no-last-save-model-only`).

## Check in the first 10 steps

- The log shows `BalancedPackedSFTDataLoader: window_steps 2` (the loader's default: the 2 micro-batches of a step
  on 28 GPUs) and the first launch excludes
  `dataloader,lr_scheduler,train_state` from loading.
- LR at step 1 is 6.025e-5 (W&B `lr`), falling by about 3.9e-9 a step (3.0e-5 over 7,774 steps) to 3.0e-5 at the end.
- 7,340,032 tokens per step: global batch 56 rows of 131,072, 2 micro-batches per rank.
- The packer builds the same 56 rows per step on 8 GPUs x window 7 and on 28 GPUs x window 2 (checked on 20
  windows), so on the same mix and seed the loss should track a one-node run step for step. The one-node
  test run `p3-1node-1223b` (W&B project `phase3-prep`, 8 GPUs, window 7) runs the launch mix from the Phase 2
  step-5300 checkpoint, so its loss is a close reference here (same mix, LR schedule and seed; a different
  starting checkpoint).
- Step time about 25 s (window 2 on 28 GPUs: about 54 h for 7,774 steps).

## After a crash

Run the same command again with the same `RUN`: the run resumes from its newest complete checkpoint, data loader
included: the loader saves the stream position after the step it checkpointed (with the default window every step
ends a packing window), and goes on from there. Do not pass a new seed or `skip_rows`. If a checkpoint is
incomplete (no `.metadata`), delete that step folder first.

The saved position does not depend on the GPU count, so the run can also resume on another number of GPUs that
divides the 56 rows of a step (the 4-node script fixes HSDP 4 x 7, so that needs a changed launch; the window
follows the GPU count by default). The steps get the same documents; loss then
matches the unbroken run to about 1e-5, not bit for bit (a 4-GPU resume of an 8-GPU run, 12/23). With a
non-default `--dataloader.window_steps`, the trainer refuses a `--checkpoint.interval` that would save inside a
window.

## Checkpoints to keep

`keep-latest-k 3` deletes old checkpoints. To keep the end of pass 1 and two others, start the copier next to
the run. The steps depend on the mix: take the quarter points of `STEPS`, each rounded to the nearest multiple
of 50 (checkpoints land every 50 steps), with the pass-1 point rounded down so it holds only pass-1 data. For the
launch mix (7,774 steps, pass 1 ends at step 3,887) that is 1950 3850 5850; for `mix-p3-1223` (7,290 steps, pass 1
ends at 3,645) it is 1800 3600 5450.

```
nohup bash $CODE/scripts/gpt_trainstation/phase3/node/keep_checkpoints.sh \
  /mnt/shared/charlie/phase3/runs/$RUN/dump 1950 3850 5850 > /mnt/shared/charlie/phase3/runs/$RUN/logs/keep.log 2>&1 &
```

It copies each step to `dump/keep/step-N` (41 GB each) once the save is complete.

## Traps

- Without `--checkpoint.no-load-only` the run saves nothing (the pretraining config sets `load_only`); the 4-node
  script passes it.
- Without `--checkpoint.no-last-save-model-only` the last save has no optimizer state; the 4-node script passes it.
- `--training.steps` sets the LR schedule length; use the mix's value from the table above (`STEPS`; the launcher
  defaults to 7002, which is not right for either mix).
- To stop a run, stop the launcher's torchrun on every node; do not edit launch scripts on shared disk while a
  run started from them is running (bash reads scripts as it goes).
