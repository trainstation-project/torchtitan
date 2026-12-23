# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resume of BalancedPackedSFTDataLoader's packer from its saved state."""

import json

import grain.python as grain
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from torchtitan.components.data.pretokenized import (
    _BalancedPacker,
    BalancedPackedSFTDataLoader,
)
from torchtitan.components.data.types import DatasetBuildContext

CAP = 256


def _write_rows(path, num_rows: int) -> None:
    rng = np.random.default_rng(0)
    lengths = rng.integers(8, CAP, size=num_rows)
    ids = [list(range(n)) for n in lengths]
    masks = [[0] * (n // 2) + [1] * (n - n // 2) for n in lengths]
    (path / "train").mkdir()
    table = pa.table({"input_ids": ids, "loss_mask": masks})
    pq.write_table(table, path / "train" / "00000.parquet")


def _packer(path, *, rank: int, world: int, window_steps: int) -> _BalancedPacker:
    context = DatasetBuildContext(
        tokenizer=None,
        max_context_length=CAP,
        num_tokens_per_batch=CAP,
        read_options=grain.ReadOptions(),
        max_num_documents=None,
    )
    return _BalancedPacker(
        dataset_path=str(path),
        split="train",
        seed=7,
        window_steps=window_steps,
        world=world,
        rank=rank,
        context=context,
    )


def _ids(row) -> list[list[int]]:
    return [doc.input_ids.tolist() for doc in row]


@pytest.mark.parametrize("taken", [1, 5, 6, 9])
@pytest.mark.parametrize("window_steps", [2, 3])
def test_restore_continues_the_same_rows(
    tmp_path, taken: int, window_steps: int
) -> None:
    _write_rows(tmp_path, 300)
    for rank in range(2):
        ref = _packer(tmp_path, rank=rank, world=2, window_steps=window_steps)
        rows = [_ids(ref.next()) for _ in range(taken + 8)]

        run = _packer(tmp_path, rank=rank, world=2, window_steps=window_steps)
        for _ in range(taken):
            run.next()
        # The loader stores the state as JSON in the checkpoint.
        state = json.loads(json.dumps(run.state()))

        resumed = _packer(tmp_path, rank=rank, world=2, window_steps=window_steps)
        resumed.restore(state)
        assert [_ids(resumed.next()) for _ in range(8)] == rows[taken:]


def test_rows_fit_in_the_context(tmp_path) -> None:
    _write_rows(tmp_path, 300)
    packers = [_packer(tmp_path, rank=r, world=2, window_steps=3) for r in range(2)]
    for _ in range(6):
        rows = [p.next() for p in packers]
        for row in rows:
            assert sum(len(doc.input_ids) for doc in row) <= CAP


def test_loader_resumes_with_the_default_window(tmp_path) -> None:
    _write_rows(tmp_path, 300)
    config = BalancedPackedSFTDataLoader.Config(dataset_path=str(tmp_path))
    kwargs = dict(
        dp_world_size=2, dp_rank=0, max_context_length=CAP, num_tokens_per_batch=CAP
    )

    def build(**extra):
        return BalancedPackedSFTDataLoader(config, **kwargs, **extra)

    loader = build(num_microbatches_per_optimizer_step=3)
    try:
        assert loader._packer["window_steps"] == 3
        it = iter(loader)
        for _ in range(4):
            next(it)
        saved = loader.state_dict()
        for _ in range(3):
            next(it)
        expected = loader.state_dict()
    finally:
        loader.close()

    # Resume state still restores with the default window.
    resumed = build(num_microbatches_per_optimizer_step=3)
    try:
        resumed.load_state_dict(saved)
        it = iter(resumed)
        for _ in range(3):
            next(it)
        assert resumed.state_dict() == expected
    finally:
        resumed.close()

    config.window_steps = 5
    override = build(num_microbatches_per_optimizer_step=3)
    try:
        assert override._packer["window_steps"] == 5
    finally:
        override.close()
