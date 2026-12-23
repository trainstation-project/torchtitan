# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Default window of BalancedPackedSFTDataLoader: the micro-batches of one optimizer step."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from torchtitan.components.data.pretokenized import (
    BalancedPackedSFTDataLoader,
    resolve_window_steps,
)

CAP = 256


@pytest.mark.parametrize(
    "dp_ranks,pp_microbatches,expected", [(8, 1, 7), (28, 1, 2), (56, 1, 1), (4, 2, 14)]
)
def test_default_is_the_micro_batches_of_a_step(
    dp_ranks: int, pp_microbatches: int, expected: int
) -> None:
    # As the trainer counts them at 56 rows per optimizer step, one row per micro-batch: every data-parallel
    # rank reads gradient accumulation steps x PP micro-batches rows per step.
    gradient_accumulation_steps = 56 // (dp_ranks * pp_microbatches)
    micro_batches = gradient_accumulation_steps * pp_microbatches
    assert resolve_window_steps(0, micro_batches) == expected


def test_positive_value_overrides() -> None:
    assert resolve_window_steps(32, 7) == 32
    assert resolve_window_steps(3, None) == 3


def test_errors() -> None:
    with pytest.raises(ValueError, match="num_microbatches_per_optimizer_step"):
        resolve_window_steps(0, None)
    with pytest.raises(ValueError, match=">= 0"):
        resolve_window_steps(-1, 7)


def test_loader_uses_the_resolved_window(tmp_path) -> None:
    rng = np.random.default_rng(0)
    lengths = rng.integers(8, CAP, size=200)
    (tmp_path / "train").mkdir()
    pq.write_table(
        pa.table(
            {
                "input_ids": [list(range(n)) for n in lengths],
                "loss_mask": [[1] * n for n in lengths],
            }
        ),
        tmp_path / "train" / "00000.parquet",
    )
    kwargs = dict(
        dp_world_size=2, dp_rank=0, max_context_length=CAP, num_tokens_per_batch=CAP
    )
    for window_steps, expected in [(0, 3), (5, 5)]:
        config = BalancedPackedSFTDataLoader.Config(
            dataset_path=str(tmp_path), window_steps=window_steps
        )
        loader = BalancedPackedSFTDataLoader(
            config, num_microbatches_per_optimizer_step=3, **kwargs
        )
        try:
            assert loader.window_steps == expected
            next(iter(loader))
        finally:
            loader.close()
