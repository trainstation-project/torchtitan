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
import math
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
from torchtitan.components.data.types import (
    DatasetBuildContext,
    DatasetIterationPolicy,
)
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


_STATE_VERSION = 2  # version 1: the window start and rows taken (unmerged PR 58), not portable


class _BalancedPacker:
    """The packing of BalancedPackedSFTDataLoader, in its worker process (numpy only)."""

    def __init__(self, *, dataset_path, split, seed, window_steps, world, rank, context: DatasetBuildContext):
        import grain.python as grain

        self.g, self.world, self.rank, self.cap = window_steps, world, rank, context.num_tokens_per_batch
        self.seed, self.window = seed, 0
        # Every rank reads the whole stream (dp_world_size=1): packing is global, then each rank keeps its row.
        policy = DatasetIterationPolicy(
            seed=seed, shuffle=True, repeat=True, dp_rank=0, dp_world_size=1, streaming_shuffle_buffer_size=1
        )
        # A grain MapDataset: the shuffled, repeated stream by index, None where a row was filtered out.
        self.dataset = pretokenized_sft_dataset(dataset_path, split=split).build(
            context=context, dataset_iteration_policy=policy
        )
        if not isinstance(self.dataset, grain.MapDataset):
            raise TypeError("balanced packing needs a random-access dataset")
        self.index = 0  # next stream index to read
        self.pending: list[tuple[int, Any]] = []  # (stream index, document) left over from the last window
        self.steps: list[list[Any]] = []

    def _read(self) -> tuple[int, Any]:
        while True:
            i, self.index = self.index, self.index + 1
            doc = self.dataset[i]
            if doc is not None:
                return i, doc

    def pack_window(self) -> None:
        cap, world, g = self.cap, self.world, self.g
        entries = self.pending
        total = sum(len(d.input_ids) for _, d in entries)
        while total < world * g * cap:
            entries.append(self._read())
            total += len(entries[-1][1].input_ids)
        docs = [d for _, d in entries]
        # First-fit decreasing into rows (ties broken by stream order: deterministic on every rank).
        rows: list[list[int]] = []
        free: list[int] = []
        for i in sorted(range(len(docs)), key=lambda i: (-len(docs[i].input_ids), i)):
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
        cost = {r: sum(n + n * n / 30000.0 for n in (len(docs[i].input_ids) for i in rows[r])) for r in keep}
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
        return self.steps.pop(0)

    def state(self) -> dict[str, Any] | None:
        """Where the stream is after the last row handed out, or None inside a window.

        At a window boundary the position is global (the next window, the next stream index and the documents left
        over for it), so it resumes with any number of ranks and any window size. Inside a window it is not saved.
        """
        if self.steps:
            return None
        return {"window": self.window, "index": self.index, "pending": [i for i, _ in self.pending]}

    def restore(self, state: dict[str, Any]) -> None:
        self.window, self.index = state["window"], state["index"]
        self.pending = [(i, self.dataset[i]) for i in state["pending"]]
        self.steps = []


def _balanced_worker(kwargs: dict, queue, skip: int = 0, state: dict | None = None) -> None:
    try:
        packer = _BalancedPacker(**kwargs)
        if state is not None:  # a resumed run: go on from the window boundary it stopped at
            packer.restore(state)
        for _ in range(skip):
            packer.next()
        while True:
            row = packer.next()
            queue.put((row, packer.state()))
    except Exception:  # surface loader errors in the trainer
        queue.put(RuntimeError(f"balanced packing worker failed:\n{traceback.format_exc()}"))


def resolve_window_steps(window_steps: int, num_microbatches_per_optimizer_step: int | None) -> int:
    """The global micro-batches BalancedPackedSFTDataLoader packs together: ``window_steps`` when positive, else (0) the
    micro-batches of one optimizer step."""
    if window_steps < 0:
        raise ValueError(f"dataloader.window_steps must be >= 0, got {window_steps}")
    if window_steps > 0:
        return window_steps
    if num_microbatches_per_optimizer_step is None or num_microbatches_per_optimizer_step < 1:
        raise ValueError(
            "dataloader.window_steps 0 means the micro-batches of one optimizer step, but the caller did not "
            "pass num_microbatches_per_optimizer_step; set --dataloader.window_steps to a positive value"
        )
    return num_microbatches_per_optimizer_step


class BalancedPackedSFTDataLoader(BaseDataLoader):
    """Packed SFT rows from a pretokenized directory, with equal cost on every data-parallel rank.

    Attention cost grows with document length squared, so with per-rank packing one rank can get a single 128K
    document while another gets short ones, and every rank waits for the slowest. Here every rank reads the same
    shuffled stream and runs the same deterministic packing, then keeps its own row: the documents of
    ``window_steps`` x ``dp_world_size`` rows are packed by first-fit decreasing, the rows are sorted by cost
    (sum of n + n^2 / 30000 over their documents) and dealt ``dp_world_size`` at a time, one step each, the steps
    of a window in a random order (the same on every rank).
    Positions restart at every document, so neither attention nor a label crosses documents. Packing runs in a
    spawned process (in a thread it holds the GIL against training).

    Resume: ``state_dict`` holds the stream position after the last packing window handed out in full. It does not
    depend on the number of ranks or the window size, so a run can resume on a different data-parallel degree or
    window. Inside a window there is no resumable position: periodic checkpoints must fall on window boundaries
    (``checkpoint_steps``, checked by the trainer at startup; with the default window every step is one), and a
    final save inside a window stores an incomplete marker that raises on load.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset_path: str
        """Directory holding ``<split>/*.parquet``."""

        split: Annotated[str, tyro.conf.Suppress] = "train"

        seed: int = 42

        window_steps: int = 0
        """Global micro-batches (one micro-batch on every rank) packed and balanced together. 0 (the default) means
        the micro-batches of one optimizer step (gradient accumulation steps x PP micro-batches), so cost sorting only
        balances the GPUs within a step: 7 on 8 GPUs and 2 on 28 GPUs at 56 rows of 128K per step, 1 when every
        GPU runs one micro-batch per step. A positive value overrides it. Rows are sorted by cost only inside a
        window, so a window that spans optimizer steps groups rows of similar cost into the same step and makes
        steps lumpy (all long rows, or all short rows)."""

        skip_rows: int = 0
        """Rows of the stream to skip on every rank before the first one (to replay a run from a known step:
        steps x gradient accumulation steps). A multiple of the window, so the run starts at a window boundary.
        Not used when the checkpoint restores the loader's position."""

    def __init__(self, config: Config, *, dp_world_size: int, dp_rank: int, max_context_length: int,
                 num_tokens_per_batch: int, num_microbatches_per_optimizer_step: int | None = None,
                 **kwargs: Any) -> None:
        import grain.python as grain

        window_steps = resolve_window_steps(config.window_steps, num_microbatches_per_optimizer_step)
        self.window_steps = window_steps
        if config.skip_rows < 0 or config.skip_rows % window_steps:
            raise ValueError(
                f"dataloader.skip_rows ({config.skip_rows}) must be a nonnegative multiple of the window "
                f"({window_steps} rows per rank)"
            )
        # Optimizer steps between window boundaries, the only positions the loader can resume from.
        self.checkpoint_steps = window_steps // math.gcd(window_steps, num_microbatches_per_optimizer_step or 1)
        logger.info(
            f"BalancedPackedSFTDataLoader: window_steps {window_steps} (configured {config.window_steps}, "
            f"micro-batches per optimizer step {num_microbatches_per_optimizer_step})"
        )

        self.max_num_documents = config.max_num_documents
        context = DatasetBuildContext(
            tokenizer=None, max_context_length=max_context_length, num_tokens_per_batch=num_tokens_per_batch,
            read_options=grain.ReadOptions(), max_num_documents=config.max_num_documents,
        )
        self._collate = TextCollator(TextCollator.Config(), context=context)
        packer = dict(
            dataset_path=config.dataset_path, split=config.split, seed=config.seed, window_steps=window_steps,
            world=dp_world_size, rank=dp_rank, context=context,
        )
        self._packer = packer
        self._check = {"seed": config.seed, "split": config.split, "row_tokens": num_tokens_per_batch}
        self._skip_rows = config.skip_rows
        # The state after the last row handed to the trainer: "fresh" before the first row, "boundary" with the
        # packer's position after a completed window, "incomplete" inside one.
        self._state: dict[str, Any] = {"kind": "fresh"}
        self._start(skip=config.skip_rows)

    def _start(self, *, skip: int = 0, state: dict[str, Any] | None = None) -> None:
        ctx = mp.get_context("spawn")
        self._queue = ctx.Queue(maxsize=12)
        self._proc = ctx.Process(target=_balanced_worker, args=(self._packer, self._queue, skip, state), daemon=True)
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
            row, state = item
            self._state = {"kind": "boundary", **state} if state is not None else {"kind": "incomplete"}
            yield self._collate(row)

    def state_dict(self) -> dict[str, Any]:
        # One JSON string: the checkpointer flattens nested values into keys, which must exist again when loading.
        # The state is the same on every rank (they all pack the same stream).
        if self._state["kind"] == "incomplete":
            logger.warning(
                "BalancedPackedSFTDataLoader: saving inside a packing window; this checkpoint cannot restore the "
                "data loader (load it with --checkpoint.exclude_from_loading dataloader)"
            )
        return {"packer": json.dumps({"version": _STATE_VERSION, **self._check, **self._state})}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state = json.loads(state_dict["packer"]) if state_dict.get("packer") else {}
        if state.get("version") != _STATE_VERSION:
            raise ValueError(
                f"unsupported BalancedPackedSFTDataLoader state (version {state.get('version')}, expected "
                f"{_STATE_VERSION}); load the checkpoint with --checkpoint.exclude_from_loading dataloader"
            )
        if state["kind"] == "incomplete":
            raise ValueError(
                "the checkpoint was saved inside a packing window, so it holds no data loader position; resume from "
                "a checkpoint at a window boundary, or load this one with --checkpoint.exclude_from_loading dataloader "
                "to start the data stream again"
            )
        for key, value in self._check.items():
            if state[key] != value:
                raise ValueError(
                    f"BalancedPackedSFTDataLoader: the checkpoint has {key} {state[key]}, this run {value}; the "
                    "position only applies to the same stream (exclude dataloader from loading to start it again)"
                )
        if state["kind"] == "fresh":
            return
        if self._skip_rows:
            raise ValueError(
                "dataloader.skip_rows is set but the checkpoint restores the data loader's position; drop one of them"
            )
        self.close()
        self._state = state
        self._start(state={k: state[k] for k in ("window", "index", "pending")})

    def close(self) -> None:
        if self._proc.is_alive():
            self._proc.terminate()
