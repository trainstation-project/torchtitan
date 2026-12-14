# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""torchtitan.train with one addition: SFT_STOP_AT_STEP=N ends the loop once step N is done, without changing
training.steps, so the LR schedule is that of an uninterrupted run and the same command later resumes from the
step-N checkpoint. N must be a checkpoint step (a multiple of the checkpoint interval, as in the drivers):
otherwise no checkpoint is written at N. Same switch as scripts/granite_reasoning_sft/tt_train.py."""
import os
import runpy


def main() -> None:
    _stop_at = int(os.environ.get("SFT_STOP_AT_STEP", "0") or 0)
    if _stop_at > 0:
        from torchtitan.trainer import Trainer

        _orig_should_continue = Trainer.should_continue_training

        def _should_continue(self) -> bool:
            return self.step < _stop_at and _orig_should_continue(self)

        Trainer.should_continue_training = _should_continue

    runpy.run_module("torchtitan.train", run_name="__main__")


# Data-loader workers are spawned and import this file again: only the launched process may train.
if __name__ == "__main__":
    main()
