# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pretokenized SFT data with a fixed number of documents per optimizer step.

SkyRL's SFT trainer takes ``batch_size`` examples per step whatever their length; torchtitan's loaders fill a
fixed token budget instead. ``DocBatchSFTDataLoader`` keeps the SkyRL definition, so a recipe written as
"N examples per step for S steps" trains on the same amount of data per step and per epoch.

Every rank computes the same plan from the document lengths: epoch ``e`` is a permutation of the documents
seeded by (seed, e); step ``s`` takes the next ``docs_per_step`` of them and deals them to the data-parallel
ranks, longest first, each to the rank with the fewest tokens so far. A rank packs its documents into one flat
token batch (positions restart at every document, so neither attention nor a label crosses documents), padded
to the step's largest rank load rounded up to ``pad_multiple``. The batch size therefore changes from step to
step. The only state is the number of batches handed out, so a run resumes exactly where it stopped.

Rows are ``input_ids`` and ``loss_mask`` as in ``torchtitan/components/data/pretokenized.py``.
"""

import glob
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from torchtitan.components.data.collators import HAS_PIN_MEMORY, TrainerBatch
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.loss import IGNORE_INDEX

logger = logging.getLogger(__name__)


def deal(lengths: np.ndarray, world: int) -> list[list[int]]:
    """Indices into ``lengths`` for each rank: longest first, each to the rank with the fewest tokens."""
    loads = [0] * world
    out: list[list[int]] = [[] for _ in range(world)]
    for i in sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i)):
        r = min(range(world), key=lambda r: (loads[r], r))
        out[r].append(i)
        loads[r] += int(lengths[i])
    return out


class DocBatchSFTDataLoader(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset_path: str
        """A parquet file, or a directory of them."""

        docs_per_step: int = 64
        """Documents per batch, over all data-parallel ranks."""

        seed: int = 42
        shuffle: bool = True
        repeat: bool = True
        """False: one pass and stop."""

        pad_multiple: int = 1024

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        max_context_length: int,
        **kwargs: Any,
    ) -> None:
        import datasets
        import pyarrow.compute as pc

        self.config = config
        self.world, self.rank, self.max_len = dp_world_size, dp_rank, max_context_length
        path = config.dataset_path
        files = (
            sorted(glob.glob(os.path.join(path, "*.parquet")))
            if os.path.isdir(path)
            else [path]
        )
        if not files or not all(os.path.isfile(f) for f in files):
            raise FileNotFoundError(f"no parquet data at {path}")
        ds = datasets.load_dataset(
            "parquet",
            data_files=files,
            split="train",
            columns=["input_ids", "loss_mask"],
        )
        self.ds = ds.with_format("numpy")
        n = (
            pc.list_value_length(ds.data.column("input_ids"))
            .to_numpy(zero_copy_only=False)
            .astype(np.int64)
        )
        # A document of n tokens gives n - 1 input positions; longer ones are cut to max_context_length inputs.
        self.lengths = np.clip(n, 1, max_context_length + 1) - 1
        self.num_docs = len(n)
        k = config.docs_per_step
        self.steps_per_epoch = -(
            -self.num_docs // k
        )  # the last batch of an epoch may be smaller
        self._step = 0
        self._epoch_perm: tuple[int, np.ndarray] | None = None
        if dp_rank == 0:
            logger.info(
                f"DocBatchSFTDataLoader: {self.num_docs} documents, {int(self.lengths.sum())} input tokens, "
                f"{k} per step, {self.steps_per_epoch} steps per epoch, shuffle={config.shuffle}, seed={config.seed}"
            )

    def _perm(self, epoch: int) -> np.ndarray:
        if self._epoch_perm is None or self._epoch_perm[0] != epoch:
            if self.config.shuffle:
                perm = np.random.default_rng([self.config.seed, epoch]).permutation(
                    self.num_docs
                )
            else:
                perm = np.arange(self.num_docs)
            self._epoch_perm = (epoch, perm)
        return self._epoch_perm[1]

    def plan(self, step: int) -> tuple[np.ndarray, int]:
        """(this rank's document ids, the batch size in tokens) of global step ``step``."""
        epoch, i = divmod(step, self.steps_per_epoch)
        k = self.config.docs_per_step
        ids = self._perm(epoch)[i * k : (i + 1) * k]
        lengths = self.lengths[ids]
        parts = deal(lengths, self.world)
        load = max(int(lengths[p].sum()) for p in parts)
        m = self.config.pad_multiple
        return ids[parts[self.rank]], max(m, -(-load // m) * m)

    def _batch(self, step: int) -> TrainerBatch:
        ids, size = self.plan(step)
        input_ids = torch.zeros(size, dtype=torch.int64, pin_memory=HAS_PIN_MEMORY)
        positions = torch.zeros(size, dtype=torch.int64, pin_memory=HAS_PIN_MEMORY)
        labels = torch.full(
            (size,), IGNORE_INDEX, dtype=torch.int64, pin_memory=HAS_PIN_MEMORY
        )
        padding_mask = torch.ones(size, dtype=torch.bool, pin_memory=HAS_PIN_MEMORY)
        at = 0
        for doc in ids:
            row = self.ds[int(doc)]
            tok = np.asarray(row["input_ids"], dtype=np.int64)
            mask = np.asarray(row["loss_mask"])
            n = min(len(tok), self.max_len + 1)
            if n < 2:
                continue
            lab = tok[1:n].copy()
            lab[mask[1:n] == 0] = IGNORE_INDEX
            input_ids[at : at + n - 1] = torch.from_numpy(tok[: n - 1])
            labels[at : at + n - 1] = torch.from_numpy(lab)
            positions[at : at + n - 1] = torch.arange(n - 1)
            padding_mask[at : at + n - 1] = False
            at += n - 1
        if at < size:
            positions[at:] = torch.arange(size - at) % self.max_len
        return {
            "input": input_ids,
            "labels": labels,
            "positions": positions,
            "padding_mask": padding_mask,
            "num_valid_tokens": int((labels != IGNORE_INDEX).sum()),
        }

    def __iter__(self) -> Iterator[TrainerBatch]:
        while self.config.repeat or self._step < self.steps_per_epoch:
            batch = self._batch(self._step)
            self._step += 1
            yield batch

    def state_dict(self) -> dict[str, Any]:
        return {"step": self._step}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._step = int(state_dict.get("step", 0))
