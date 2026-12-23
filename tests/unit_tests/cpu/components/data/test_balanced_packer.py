# Copyright (c) 2026, trainstation team

"""Resume of BalancedPackedSFTDataLoader at packing-window boundaries."""

import collections
import json
from dataclasses import asdict
from types import SimpleNamespace

import grain.python as grain
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from torchtitan.components.checkpointer.base import BaseCheckpointManager
from torchtitan.components.data.pretokenized import (
    _BalancedPacker,
    BalancedPackedSFTDataLoader,
    WindowStart,
)
from torchtitan.components.data.types import DatasetBuildContext

CAP = 256
ID0 = 100_000  # the first token of row k is ID0 + k: a document id


def _write_rows(path, num_rows: int) -> None:
    rng = np.random.default_rng(0)
    lengths = rng.integers(8, CAP, size=num_rows)
    ids = [[ID0 + k] + list(range(n - 1)) for k, n in enumerate(lengths)]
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


def _ids(row) -> list[int]:
    return [int(doc.input_ids[0]) for doc in row]


def _saved(window_start: WindowStart) -> WindowStart:
    """``window_start`` after a round trip through the checkpoint's JSON."""
    return WindowStart(**json.loads(json.dumps(asdict(window_start))))


def _steps(packers, num_steps: int, microbatches: int, state=None):
    """Documents of each optimizer step over all ranks (a sorted list of ids)."""
    for p in packers:
        if state is not None:
            p.restore(_saved(state))
    steps = []
    for _ in range(num_steps):
        docs = []
        for p in packers:
            for _ in range(microbatches):
                docs += _ids(p.next())
        steps.append(sorted(docs))
    return steps


def _boundary(path, *, world: int, window_steps: int, windows: int):
    """The state of rank 0 after ``windows`` windows."""
    p = _packer(path, rank=0, world=world, window_steps=window_steps)
    for k in range(1, windows * window_steps + 1):
        p.next()
        # A position only after the last row of a window.
        assert (p.next_window_start() is None) == (k % window_steps != 0)
    return p.next_window_start()


@pytest.mark.parametrize("world,window_steps", [(2, 3), (3, 1)])
def test_restore_at_a_boundary_continues_the_same_rows(
    tmp_path, world: int, window_steps: int
) -> None:
    _write_rows(tmp_path, 600)
    state = _boundary(tmp_path, world=world, window_steps=window_steps, windows=2)
    for rank in range(world):
        ref = _packer(tmp_path, rank=rank, world=world, window_steps=window_steps)
        rows = [_ids(ref.next()) for _ in range(5 * window_steps)]
        resumed = _packer(tmp_path, rank=rank, world=world, window_steps=window_steps)
        resumed.restore(_saved(state))
        assert [_ids(resumed.next()) for _ in range(3 * window_steps)] == rows[
            2 * window_steps :
        ]


def test_restore_on_another_world_size_keeps_the_documents_of_every_step(
    tmp_path,
) -> None:
    # 56 rows per optimizer step and per window: 8 ranks x 7, 28 x 2, 4 x 14.
    _write_rows(tmp_path, 3000)
    configs = [(8, 7), (28, 2), (4, 14)]
    ref = {
        (w, g): _steps(
            [_packer(tmp_path, rank=r, world=w, window_steps=g) for r in range(w)],
            5,
            g,
        )
        for w, g in configs
    }
    # The same documents in every step, whatever the world size.
    assert ref[(28, 2)] == ref[(8, 7)] and ref[(4, 14)] == ref[(8, 7)]
    for saved in configs:
        state = _boundary(tmp_path, world=saved[0], window_steps=saved[1], windows=2)
        for w, g in configs:
            packers = [
                _packer(tmp_path, rank=r, world=w, window_steps=g) for r in range(w)
            ]
            assert _steps(packers, 3, g, state) == ref[saved][2:], (saved, (w, g))


def test_a_different_window_size_neither_skips_nor_repeats(tmp_path) -> None:
    _write_rows(tmp_path, 3000)
    before = _packer(tmp_path, rank=0, world=4, window_steps=7)
    trained = collections.Counter()
    for _ in range(2 * 7):
        trained.update(_ids(before.next()))
    others = [_packer(tmp_path, rank=r, world=4, window_steps=7) for r in range(1, 4)]
    for p in others:
        for _ in range(2 * 7):
            trained.update(_ids(p.next()))
    state = before.next_window_start()
    # Restore into 2 ranks x window 5 (10 rows per window instead of 28).
    after = [_packer(tmp_path, rank=r, world=2, window_steps=5) for r in range(2)]
    for p in after:
        p.restore(_saved(state))
        for _ in range(4 * 5):
            trained.update(_ids(p.next()))
    p = after[0]
    read = collections.Counter(
        int(p.dataset[i].input_ids[0])
        for i in range(p.index)
        if p.dataset[i] is not None
    )
    left = collections.Counter(int(d.input_ids[0]) for _, d in p.pending)
    # Every document read from the stream is trained once or still waits.
    assert trained + left == read


def test_rows_fit_in_the_context(tmp_path) -> None:
    _write_rows(tmp_path, 300)
    packers = [_packer(tmp_path, rank=r, world=2, window_steps=3) for r in range(2)]
    for _ in range(6):
        rows = [p.next() for p in packers]
        for row in rows:
            assert sum(len(doc.input_ids) for doc in row) <= CAP


def _loader(path, max_context_length: int = CAP, **config):
    return BalancedPackedSFTDataLoader(
        BalancedPackedSFTDataLoader.Config(dataset_path=str(path), **config),
        dp_world_size=2,
        dp_rank=0,
        max_context_length=max_context_length,
        num_tokens_per_batch=CAP,
        num_microbatches_per_optimizer_step=3,
    )


def _take(loader, n: int):
    it = iter(loader)
    return [next(it)["input"].tolist() for _ in range(n)]


def test_loader_state_at_and_inside_a_window(tmp_path) -> None:
    _write_rows(tmp_path, 300)
    loader = _loader(tmp_path)
    try:
        assert loader.window_steps == 3 and loader.resumable_interval == 1
        fresh = json.loads(loader.state_dict()["packer"])["window_start"]
        assert fresh == {"window": 0, "index": 0, "pending": []}
        _take(loader, 3)
        boundary = loader.state_dict()
        assert json.loads(boundary["packer"])["window_start"]["window"] == 1
        expected = _take(loader, 4)
        inside = loader.state_dict()
        assert json.loads(inside["packer"])["window_start"] is None
    finally:
        loader.close()

    resumed = _loader(tmp_path)
    try:
        resumed.load_state_dict(boundary)
        assert _take(resumed, 4) == expected
        with pytest.raises(ValueError, match="inside a packing window"):
            resumed.load_state_dict(inside)
    finally:
        resumed.close()


def test_loader_rejects_other_streams(tmp_path) -> None:
    _write_rows(tmp_path, 300)
    loader = _loader(tmp_path)
    try:
        _take(loader, 3)
        state = loader.state_dict()
    finally:
        loader.close()
    other = _loader(tmp_path, seed=1)
    try:
        with pytest.raises(ValueError, match="seed"):
            other.load_state_dict(state)
    finally:
        other.close()
    shorter = _loader(tmp_path, max_context_length=CAP // 2)
    try:
        with pytest.raises(ValueError, match="max_context_length"):
            shorter.load_state_dict(state)
    finally:
        shorter.close()
    wide = _loader(tmp_path, window_steps=32)
    try:
        # 32 rows per window, 3 per optimizer step: a boundary every 32 steps.
        assert wide.resumable_interval == 32
    finally:
        wide.close()


def _check(
    resumable_interval: int, *, interval: int, loaded: int = 0, total: int = 1000, **kw
):
    manager = SimpleNamespace(
        enable=kw.get("enable", True),
        load_only=kw.get("load_only", False),
        interval=interval,
        enable_first_step_checkpoint=kw.get("first", False),
    )
    BaseCheckpointManager.check_save_steps(
        manager,
        loaded_step=loaded,
        total_steps=total,
        resumable_interval=resumable_interval,
    )


def test_checkpoint_schedule_must_fall_on_window_boundaries() -> None:
    _check(1, interval=7, loaded=3, first=True)  # the default window: always fine
    _check(16, interval=48)
    with pytest.raises(ValueError, match="checkpoint.interval"):
        _check(16, interval=50)
    with pytest.raises(ValueError, match="step 96"):
        _check(16, interval=48, loaded=50)  # resumed off the schedule
    with pytest.raises(ValueError, match="first_step"):
        _check(16, interval=48, first=True)
    _check(16, interval=50, enable=False)
    _check(16, interval=50, load_only=True)
    _check(16, interval=48, total=50)  # only the final save (step 50) is left
