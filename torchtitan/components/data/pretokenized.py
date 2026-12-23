# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pretokenized SFT data: parquet rows of ``input_ids`` and ``loss_mask``.

The data is a directory with one subdirectory per split::

    <dataset_path>/train/*.parquet
    <dataset_path>/eval/*.parquet

Each row has ``input_ids`` (list of ints) and ``loss_mask`` (list of 0/1 of the
same length). ``loss_mask[j] == 1`` means token ``j`` is a training target,
predicted from the tokens before it.
"""

import glob
import json
import logging
import multiprocessing as mp
import os
import queue
import traceback
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import tyro

from torchtitan.components.data.collators import TextCollator, TrainerBatch
from torchtitan.components.data.dataset import (
    SampleProcessor,
    SingleDatasetConfig,
    TextSequence,
)
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.sources import HuggingFaceRandomAccessSource
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
from torchtitan.components.loss import IGNORE_INDEX

__all__ = [
    "BalancedPackedSFTDataLoader",
    "PretokenizedSFTProcessor",
    "pretokenized_sft_dataset",
]

logger = logging.getLogger(__name__)


class PretokenizedSFTProcessor(SampleProcessor):
    """Turns one pretokenized row into a next-token ``TextSequence``.

    Inputs are ``input_ids[:-1]`` and labels ``input_ids[1:]``, with
    ``IGNORE_INDEX`` wherever ``loss_mask[1:] == 0``. A row longer than
    ``max_context_length + 1`` tokens is truncated to that length, so the model
    sees at most ``max_context_length`` tokens (SkyRL's pretokenized loader
    truncates at ``max_length`` the same way). Rows left without a supervised
    label are dropped (``None``), as SkyRL drops rows with an empty loss window.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        pass

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        del config
        self._max_context_length = context.max_context_length
        self._logged_truncation = False

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator
    ) -> TextSequence | None:
        del rng
        input_ids = np.asarray(sample["input_ids"], dtype=np.int64)
        loss_mask = np.asarray(sample["loss_mask"])
        if input_ids.ndim != 1 or input_ids.shape != loss_mask.shape:
            raise ValueError(
                "input_ids and loss_mask must be 1-D and of equal length, got "
                f"{input_ids.shape} and {loss_mask.shape}."
            )

        num_tokens = min(len(input_ids), self._max_context_length + 1)
        if num_tokens < len(input_ids) and not self._logged_truncation:
            logger.warning(
                f"Truncating pretokenized rows longer than max_context_length + 1 "
                f"= {self._max_context_length + 1} tokens (logged once)."
            )
            self._logged_truncation = True
        if num_tokens < 2:
            return None

        labels = input_ids[1:num_tokens].copy()
        labels[loss_mask[1:num_tokens] == 0] = IGNORE_INDEX
        if np.all(labels == IGNORE_INDEX):
            return None
        return TextSequence(input_ids=input_ids[: num_tokens - 1], labels=labels)


def _is_sample(sample: TextSequence | None) -> bool:
    return sample is not None


def pretokenized_sft_dataset(dataset_path: str, *, split: str) -> SingleDatasetConfig:
    """One split of a pretokenized SFT directory, as a random-access dataset.

    The parquet files are read through Hugging Face ``datasets``, which converts
    them once into a memory-mapped Arrow cache (``HF_DATASETS_CACHE``) shared by
    the ranks of a node through the page cache.
    """
    pattern = os.path.join(dataset_path, split, "*.parquet")
    if not glob.glob(pattern):
        raise FileNotFoundError(
            f"No parquet files match {pattern}; set --dataloader.dataset_path "
            "(and --validator.dataloader.dataset_path) to a directory with "
            f"{split}/*.parquet."
        )
    return SingleDatasetConfig(
        source=HuggingFaceRandomAccessSource.Config(
            path="parquet",
            # data_files names one split's files, which datasets calls "train".
            split="train",
            load_dataset_kwargs={
                "data_files": pattern,
                "columns": ["input_ids", "loss_mask"],
            },
        ),
        processor=PretokenizedSFTProcessor.Config(),
        post_filters=(_is_sample,),
    )


class _BalancedPacker:
    """The packing of BalancedPackedSFTDataLoader, in its worker process (numpy only)."""

    def __init__(
        self,
        *,
        dataset_path,
        split,
        seed,
        window_steps,
        world,
        rank,
        context: DatasetBuildContext,
    ):
        import grain.python as grain

        self.g, self.world, self.rank, self.cap = (
            window_steps,
            world,
            rank,
            context.num_tokens_per_batch,
        )
        self.seed, self.window = seed, 0
        # Every rank reads the whole stream (dp_world_size=1): packing is global, then each rank keeps its row.
        policy = DatasetIterationPolicy(
            seed=seed,
            shuffle=True,
            repeat=True,
            dp_rank=0,
            dp_world_size=1,
            streaming_shuffle_buffer_size=1,
        )
        # A grain MapDataset: the shuffled, repeated stream by index, None where a row was filtered out.
        self.dataset = pretokenized_sft_dataset(dataset_path, split=split).build(
            context=context, dataset_iteration_policy=policy
        )
        if not isinstance(self.dataset, grain.MapDataset):
            raise TypeError("balanced packing needs a random-access dataset")
        self.index = 0  # next stream index to read
        # (stream index, document) left over from the last window
        self.pending: list[tuple[int, Any]] = []
        self.steps: list[list[Any]] = []
        # The current window: number, first index, pending stream indices.
        self.start: tuple[int, int, list[int]] = (0, 0, [])
        self.taken = 0  # rows of the current window already handed out

    def _read(self) -> tuple[int, Any]:
        while True:
            i, self.index = self.index, self.index + 1
            doc = self.dataset[i]
            if doc is not None:
                return i, doc

    def pack_window(self) -> None:
        cap, world, g = self.cap, self.world, self.g
        self.start, self.taken = (
            self.window,
            self.index,
            [i for i, _ in self.pending],
        ), 0
        entries = self.pending
        total = sum(len(d.input_ids) for _, d in entries)
        while total < world * g * cap:
            entries.append(self._read())
            total += len(entries[-1][1].input_ids)
        docs = [d for _, d in entries]
        # First-fit decreasing into rows (ties broken by stream order: deterministic on every rank).
        rows: list[list[int]] = []
        free: list[int] = []
        for i in sorted(range(len(docs)), key=lambda j: (-len(docs[j].input_ids), j)):
            n = len(docs[i].input_ids)
            r = next((r for r in range(len(rows)) if free[r] >= n), None)
            if r is None:
                rows.append([])
                free.append(cap)
                r = len(rows) - 1
            rows[r].append(i)
            free[r] -= n
        # Keep the world * g fullest rows; documents of the rest wait for the next window.
        keep = sorted(range(len(rows)), key=lambda r: (free[r], r))[: world * g]
        used = {i for r in keep for i in rows[r]}
        self.pending = [entries[i] for i in range(len(docs)) if i not in used]
        # Attention costs as much per token as the rest of a Granite-3B layer at ~30K tokens.
        cost = {
            r: sum(
                n + n * n / 30000.0 for n in (len(docs[i].input_ids) for i in rows[r])
            )
            for r in keep
        }
        keep.sort(key=lambda r: (-cost[r], r))
        # Each step gets world consecutive rows by cost, so the ranks of a step have similar cost. The steps run
        # in a random order: in cost order every window would go from long to short documents. The order is
        # seeded by the window, so every rank draws the same one.
        order = np.random.default_rng((self.seed, self.window)).permutation(g)
        self.window += 1
        for s in order:  # this rank keeps one row of each step
            self.steps.append([docs[i] for i in rows[keep[s * world + self.rank]]])

    def next(self) -> list[TextSequence]:
        """The documents of this rank's next row."""
        if not self.steps:
            self.pack_window()
        self.taken += 1
        return self.steps.pop(0)

    def state(self) -> dict[str, Any]:
        """Where the stream is after the last row handed out: enough to pack its window again."""
        window, index, pending = self.start
        return {
            "window": window,
            "index": index,
            "pending": pending,
            "taken": self.taken,
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.window, self.index = state["window"], state["index"]
        self.pending = [(i, self.dataset[i]) for i in state["pending"]]
        self.steps = []
        for _ in range(state["taken"]):
            self.next()


def _balanced_worker(
    kwargs: dict, queue, skip: int = 0, state: dict | None = None
) -> None:
    try:
        packer = _BalancedPacker(**kwargs)
        if (
            state is not None
        ):  # a resumed run: pack the window it stopped in, not the stream before it
            packer.restore(state)
        for _ in range(skip):
            packer.next()
        while True:
            row = packer.next()
            queue.put((row, packer.state()))
    except Exception:  # surface loader errors in the trainer
        queue.put(
            RuntimeError(f"balanced packing worker failed:\n{traceback.format_exc()}")
        )


def resolve_window_steps(
    window_steps: int, gradient_accumulation_steps: int | None
) -> int:
    """The passes BalancedPackedSFTDataLoader packs together: ``window_steps`` when positive, else (0) the
    micro-batches of one optimizer step."""
    if window_steps < 0:
        raise ValueError(f"dataloader.window_steps must be >= 0, got {window_steps}")
    if window_steps > 0:
        return window_steps
    if gradient_accumulation_steps is None or gradient_accumulation_steps < 1:
        raise ValueError(
            "dataloader.window_steps 0 means the micro-batches of one optimizer step, but the caller did not "
            "pass gradient_accumulation_steps; set --dataloader.window_steps to a positive value"
        )
    return gradient_accumulation_steps


class BalancedPackedSFTDataLoader(BaseDataLoader):
    """Packed SFT rows from a pretokenized directory, with equal cost on every data-parallel rank.

    Attention cost grows with document length squared, so with per-rank packing one rank can get a single 128K
    document while another gets short ones, and every rank waits for the slowest. Here every rank reads the same
    shuffled stream and runs the same deterministic packing, then keeps its own row: the documents of
    ``window_steps`` x ``dp_world_size`` rows are packed by first-fit decreasing, the rows are sorted by cost
    (sum of n + n^2 / 30000 over their documents) and dealt ``dp_world_size`` at a time, one step each, the steps
    of a window in a random order (the same on every rank).
    Positions restart at every document, so neither attention nor a label crosses documents. Packing runs in a
    spawned process (in a thread it holds the GIL against training). ``state_dict`` holds where the stream was
    at the start of the current window, so a resumed run packs that one window again and goes on from its row.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset_path: str
        """Directory holding ``<split>/*.parquet``."""

        split: Annotated[str, tyro.conf.Suppress] = "train"

        seed: int = 42

        window_steps: int = 0
        """Passes packed and balanced together (one pass = one micro-batch on every rank). 0 (the default) means
        the micro-batches of one optimizer step (the trainer's gradient accumulation steps), so cost sorting only
        balances the GPUs within a step: 7 on 8 GPUs and 2 on 28 GPUs at 56 rows of 128K per step, 1 when every
        GPU runs one micro-batch per step. A positive value overrides it. Rows are sorted by cost only inside a
        window, so a window that spans optimizer steps groups rows of similar cost into the same step and makes
        steps lumpy (all long agentic traces, or all short single-turn rows)."""

        skip_rows: int = 0
        """Rows of the stream to skip on every rank before the first one (to replay a run from a known step:
        steps x gradient accumulation steps)."""

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        max_context_length: int,
        num_tokens_per_batch: int,
        gradient_accumulation_steps: int | None = None,
        **kwargs: Any,
    ) -> None:
        import grain.python as grain

        window_steps = resolve_window_steps(
            config.window_steps, gradient_accumulation_steps
        )
        self.window_steps = window_steps
        logger.info(
            f"BalancedPackedSFTDataLoader: window_steps {window_steps} "
            f"(configured {config.window_steps}, gradient accumulation steps "
            f"{gradient_accumulation_steps})"
        )
        self.max_num_documents = config.max_num_documents
        context = DatasetBuildContext(
            tokenizer=None,
            max_context_length=max_context_length,
            num_tokens_per_batch=num_tokens_per_batch,
            read_options=grain.ReadOptions(),
            max_num_documents=config.max_num_documents,
        )
        self._collate = TextCollator(TextCollator.Config(), context=context)
        packer = dict(
            dataset_path=config.dataset_path,
            split=config.split,
            seed=config.seed,
            window_steps=window_steps,
            world=dp_world_size,
            rank=dp_rank,
            context=context,
        )
        self._packer = packer
        self._rows = (
            config.skip_rows
        )  # rows of the stream handed to the trainer (or skipped)
        self._state: dict[
            str, Any
        ] | None = None  # the packer's state after the last row handed to the trainer
        self._start(skip=config.skip_rows)

    def _start(self, *, skip: int = 0, state: dict[str, Any] | None = None) -> None:
        ctx = mp.get_context("spawn")
        self._queue = ctx.Queue(maxsize=12)
        self._proc = ctx.Process(
            target=_balanced_worker,
            args=(self._packer, self._queue, skip, state),
            daemon=True,
        )
        self._proc.start()

    def __iter__(self) -> Iterator[TrainerBatch]:
        while True:
            try:
                item = self._queue.get(timeout=60)
            except queue.Empty:
                if not self._proc.is_alive():
                    raise RuntimeError("balanced packing worker died") from None
                continue
            if isinstance(item, Exception):
                raise item
            row, self._state = item
            self._rows += 1
            yield self._collate(row)

    def state_dict(self) -> dict[str, Any]:
        # One JSON string: the checkpointer flattens nested values into keys, which must exist again when loading.
        # The state is the same on every rank (they all pack the same stream).
        return {
            "rows": self._rows,
            "packer": json.dumps(self._state) if self._state else "",
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        rows, state = state_dict.get("rows", 0), state_dict.get("packer") or None
        if isinstance(state, str):
            state = json.loads(state)
        if rows != self._rows:
            self.close()
            self._rows, self._state = rows, state
            if state is not None:
                self._start(state=state)
            else:  # a checkpoint without the packer's state: read the stream again up to its row
                self._start(skip=rows)

    def close(self) -> None:
        if self._proc.is_alive():
            self._proc.terminate()
