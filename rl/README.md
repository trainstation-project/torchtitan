# Granite reasoning RL

This directory mirrors the Python and shell sources from the Granite 4.1 3B RL workspace. It keeps the original layout under `rl/` so the two asynchronous GRPO experiments can be reviewed side by side.

| Path | Contents |
|---|---|
| [grpo/rl10/](grpo/rl10/) | Three-node GRPO with a 32K rollout context, token-level importance sampling and distributed AIME evaluation |
| [grpo/rl9/](grpo/rl9/) | Two-node GRPO with a 64K rollout context |
| [grpo/trainer.py](grpo/trainer.py) | Shared policy loading, log probabilities, microbatching, group advantages and clipped loss |
| [grpo/test_grpo.py](grpo/test_grpo.py) | Component checks against TorchTitan's DAPO loss and advantage estimator |
| [grpo/long_context/](grpo/long_context/) and [grpo/analysis/](grpo/analysis/) | Kernel checks and gradient diagnostics |
| [analysis/](analysis/) and top-level scripts | Data selection, filtering, audits and plots |

## Reading RL10

Start with [recipe.py](grpo/rl10/recipe.py) and [coordinator.py](grpo/rl10/coordinator.py).
[worker.py](grpo/rl10/worker.py) uses [engine.py](grpo/rl10/engine.py) for vLLM generation and grading.
[pipeline.py](grpo/rl10/pipeline.py) consumes groups in draw order.
[packets.py](grpo/rl10/packets.py) computes advantages before dropping truncated responses from the loss.
[train.py](grpo/rl10/train.py) calls [learning.py](grpo/rl10/learning.py) for the optimizer update.
[eval_switch.py](grpo/rl10/eval_switch.py) and [eval_shard.py](grpo/rl10/eval_shard.py) coordinate evaluation.

## Before running any script

This is a source snapshot. The scripts retain the original workspace assumptions, including absolute paths, host names and paths computed from the directory hierarchy. Some scripts can write to existing run directories, launch workers or change shared state. Review these settings and select an isolated workspace before running them.

- Check both versions of `common.py` under `grpo/`, the top-level `common.py`, the launch and join scripts, and the paths in the data utilities.
- Training uses Transformers, PyTorch distributed and vLLM. The original environment also supplies a separate SFT Python environment, the reasoning evaluation harness and local SFT helpers.
- RL10 training rewards import the AIME grader from the SFT worktree. Distributed AIME evaluation loads the separate `reasoning_eval` package from the original local evaluation directory.
- Datasets, checkpoints, runtime state, logs, trackers, credentials and archived scripts are excluded. The snapshot does not provide a standalone training environment.
