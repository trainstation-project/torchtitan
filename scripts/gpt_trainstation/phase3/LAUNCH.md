# Launching the real Phase 3 run (4 nodes x 7 MI355X)

Launch after Phase 2 (`p2-28gpu-2t-phase2-1222-bw4b`, 6,812 steps) has written its final checkpoint. Phase 2 runs
with `--checkpoint.no-last-save-model-only`, so `step-6812` is a full checkpoint (model and AdamW).

## Inputs

| what | value |
|---|---|
| code | a checkout of this branch on shared storage, e.g. `git -C <repo> worktree add /mnt/shared/charlie/phase3/tt-phase3-<sha> <sha>` (do not edit it while the run uses it) |
| CKPT | `/mnt/shared/ziming/runs/phase1-4node/p2-28gpu-2t-phase2-1222-bw4b/dump/checkpoint/step-6812` (check `.metadata` exists) |
| DATA | `/mnt/shared/charlie/phase3/tok/mix-p3-1222-clean-rts-good-iflast-tb1223`: Charlie's choice of 12/22 23:45 UTC (RTS resolved + "likely good" failed rollouts, 4 passes), with the verifier-access filter (the filter itself still to be confirmed; `mix-p3-1222-rts-good-iflast-tb1223` is the same without it), if_sft_v2 with the loss on the last assistant turn only (Charlie, 12/23), and the TB2.1 terminaltraj and terminal-lego sets (terminal-lego at revision 29e0bf3d; Charlie, 12/23; README) |
| STEPS | 7860 for that mix (two passes; the LR decays linearly over `--training.steps`, so it must match the mix) |

Mixes and their steps (README has the tables):

| mix | what | STEPS |
|---|---|---|
| `mix-p3-1222-clean-rts-good-iflast-tb1223` | single-turn x2, Qwen4 agentic x4 (with the TB2.1 terminaltraj and terminal-lego sets), RTS resolved + likely good x4, verifier-access filter on SWE and RTS, if_sft_v2 loss on the last assistant turn (launch mix) | 7860 |
| `mix-p3-1222-rts-good-iflast-tb1223` | the same without the filter | 8002 |
| `mix-p3-1222-clean-rts-good-iflast` | the launch mix without terminaltraj and terminal-lego | 7736 |
| `mix-p3-1222-rts-good-iflast` | the same without the filter | 7878 |
| `mix-p3-1222-clean-rts-good` | `mix-p3-1222-clean-rts-good-iflast` with if_sft_v2 loss on every assistant turn | 7736 |
| `mix-p3-1222-rts-good` | the same without the filter | 7878 |
| `mix-p3-1222-clean-rts` | filtered, RTS resolved only | 7102 |
| `mix-p3-1222-rts` | unfiltered, RTS resolved only | 7174 |
| `mix-p3-1222-clean` | filtered, no RTS | 6952 |
| `mix-p3-1222` | no filter, no RTS (the config default and the one-node rehearsal) | 7002 |
| nodes | the 4 holder pods of the Phase 2 run (Job `gpu32-tt-holder-*`), node rank = `JOB_COMPLETION_INDEX` |
| GPUs | torchrun `--nproc_per_node 7` uses GPUs 0-6 of each node; HSDP replicate 4 (one per node) x shard 7 (inside a node) |
| W&B | project `main-runs`, `WANDB_ID=p3-28gpu-phase3-<date>`, group `phase3` |

## Start (in every holder pod, node 0 first or all at once)

```
RUN=p3-28gpu-phase3-1223a MASTER=<node 0 host IP> PORT=29840 \
CODE=/mnt/shared/charlie/phase3/tt-phase3-<sha> \
CKPT=/mnt/shared/ziming/runs/phase1-4node/p2-28gpu-2t-phase2-1222-bw4b/dump/checkpoint/step-6812 \
DATA=/mnt/shared/charlie/phase3/tok/mix-p3-1222-clean-rts-good-iflast-tb1223 STEPS=7860 WANDB_ID=p3-28gpu-phase3-1223a \
nohup bash $CODE/scripts/gpt_trainstation/phase3/node/tt_run_phase3.sh &
```

Logs: `/mnt/shared/charlie/phase3/runs/$RUN/logs/node<k>.log` (rank 0 of each node only). Checkpoints:
`runs/$RUN/dump/checkpoint/step-N` every 50 steps, latest 3 kept, written asynchronously; the last step's save is
full (`--checkpoint.no-last-save-model-only`).

## Check in the first 10 steps

- The log shows `BalancedPackedSFTDataLoader: window_steps 2` (the loader's default: the 2 micro-batches of a step
  on 28 GPUs) and the first launch excludes
  `dataloader,lr_scheduler,train_state` from loading.
- LR at step 1 is 6.025e-5 (W&B `lr`), falling by about 3.8e-9 a step (3.0e-5 over 7,860 steps) to 3.0e-5 at the end.
- 7,340,032 tokens per step: global batch 56 rows of 131,072, 2 micro-batches per rank.
- The packer builds the same 56 rows per step on 8 GPUs x window 7 and on 28 GPUs x window 2 (checked on 20
  windows), so on the same mix and seed the loss should track a one-node run step for step. The one-node
  rehearsal (`p3-1node-1222b`, W&B project `phase3-prep`) runs `mix-p3-1222`, not the launch mix, so its loss is
  only a rough reference here (same starting checkpoint and LR, different rows).
- Step time about 25 s (window 2 on 28 GPUs: about 55 h for 7,860 steps).

## After a crash

Run the same command again with the same `RUN`: the run resumes from its newest complete checkpoint, data loader
included (it packs the window it stopped in again). Do not pass a new seed or `skip_rows`. If a checkpoint is
incomplete (no `.metadata`), delete that step folder first.

## Checkpoints to keep

`keep-latest-k 3` deletes old checkpoints. To keep the end of pass 1 and two others, start the copier next to
the run. The steps depend on the mix: take the quarter points of `STEPS`, each rounded to the nearest multiple
of 50 (checkpoints land every 50 steps), with the pass-1 point rounded down so it holds only pass-1 data. For the
launch mix (7,860 steps, pass 1 ends at step 3,930) that is 1950 3900 5900; for `mix-p3-1222` (7,002 steps) it
was 1750 3500 5250.

```
nohup bash $CODE/scripts/gpt_trainstation/phase3/node/keep_checkpoints.sh \
  /mnt/shared/charlie/phase3/runs/$RUN/dump 1950 3900 5900 > /mnt/shared/charlie/phase3/runs/$RUN/logs/keep.log 2>&1 &
```

It copies each step to `dump/keep/step-N` (41 GB each) once the save is complete.

## Traps

- Without `--checkpoint.no-load-only` the run saves nothing (the pretraining config sets `load_only`); the 4-node
  script passes it.
- Without `--checkpoint.no-last-save-model-only` the last save has no optimizer state; the 4-node script passes it.
- `--training.steps` sets the LR schedule length; use the mix's value from the table above (`STEPS`; the launcher
  defaults to 7002, which is only right for `mix-p3-1222`).
- To stop a run, stop the launcher's torchrun on every node; do not edit launch scripts on shared disk while a
  run started from them is running (bash reads scripts as it goes).
