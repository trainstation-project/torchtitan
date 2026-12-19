# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan dataloader over lm-engine's Megatron datasets.

Adapts lm-engine's ``get_megatron_gpt_dataloaders``
(``lm_engine/training/data/pretraining.py``) to the ``BaseDataLoader`` contract:
the same datasets and ``MegatronBatchSampler`` produce each rank's samples,
which are flattened into the 1-D ``TrainerBatch`` layout ``TextCollator`` emits.

Shape suffix legend:
  B = samples per local micro batch, S = sequence length, T = B * S tokens
"""

from __future__ import annotations

import json
import logging
import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
import torch
import tyro

from torchtitan.components.data.collators import HAS_PIN_MEMORY, TrainerBatch
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.tokenizer import BaseTokenizer

from . import utils
from .blended_dataset import BlendedDataset
from .builder import build
from .concatenated_dataset import ConcatenatedDataset
from .gpt_dataset import GPTDataset
from .sampler import BalanceSegment, CostBalancedBatchSampler, MegatronBatchSampler
from .utils import Split

__all__ = ["MegatronDataLoader"]

logger = logging.getLogger(__name__)

# 2: one global consumed_samples plus the index fingerprint (1 was per rank).
# 3: index_fingerprint is JSON {"index": fingerprint, "sampler": {"segment",
#    "cost", "served"}}: the sampling setup, the balancing cost and the samples of
#    the open window already served, so a resume is exact under any change of DP
#    degree, micro-batch size, balance_window or cost. The keys stay those of 2:
#    DCP loads exactly the keys state_dict returns, so a new key would make older
#    checkpoints fail to load. Version 2 is still read; it cannot be exact if the
#    setup changed, since it does not record it.
_STATE_VERSION = 3
# The cost the balancing sorts by (``sample_cost``). A checkpoint records it: a
# resume with another cost finishes the open window from its recorded served
# samples instead of rebuilding the window.
_BALANCE_COST = "attention_sum_n2"


def _fingerprint(
    dataset: BlendedDataset | ConcatenatedDataset | GPTDataset,
) -> str:
    """Identify the sample order: the cache hash of each built index."""
    if isinstance(dataset, ConcatenatedDataset):
        # Its parts are Subsets of GPTDatasets; it has no hash of its own.
        return ",".join(
            subset.dataset.unique_description_hash for subset in dataset.datasets
        )
    return dataset.unique_description_hash


class _DocumentPositions(torch.utils.data.Dataset):
    """A Megatron dataset whose samples also carry ``positions``: each token's
    position in its document piece, restarting at 0 at every piece."""

    def __init__(
        self, dataset: BlendedDataset | ConcatenatedDataset | GPTDataset
    ) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        lengths = self.dataset.document_lengths(idx)
        starts = np.cumsum(lengths) - lengths
        positions = np.arange(int(lengths.sum()), dtype=np.int64) - np.repeat(
            starts, lengths
        )
        return {**self.dataset[idx], "positions": positions}


class MegatronDataLoader(BaseDataLoader):
    """Megatron ``.bin``/``.idx`` token data with lm-engine's sample order.

    Each sample is ``sequence_length + 1`` tokens drawn across document
    boundaries (Megatron's concat-then-split), shifted into input and labels.
    A sample is one causal attention segment, as in lm-engine, or with
    ``document_masking`` one segment per document piece; ``balance_window``
    then evens out the attention cost across data-parallel ranks.

    ``num_train_tokens`` is the run's global token budget
    (``training.steps * num_tokens_per_train_step``); it sizes the index when
    ``config.num_samples`` is None.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        data_paths: list[str]
        """Megatron dataset prefixes (``<prefix>.bin`` / ``<prefix>.idx``); an
        ``msc://`` prefix reads through the multi-storage client."""

        sequence_length: Annotated[int, tyro.conf.Suppress]

        num_samples: Annotated[int | None, tyro.conf.Suppress] = None
        """Global samples to index for ``split_name``. ``None`` derives it, as
        lm-engine does, from the trainer's ``training.steps * global batch``
        (``num_train_tokens / sequence_length``). The value is part of the
        index cache key, so changing it (e.g. a different step count) gives a
        different sample order."""

        data_weights: list[float] | None = None
        """Sampling weight per prefix (BlendedDataset); None concatenates the
        datasets in proportion to their size (ConcatenatedDataset)."""

        split: Annotated[str, tyro.conf.Suppress] = "969,30,1"
        """train,valid,test ratios over each dataset's sequences."""

        split_name: Annotated[
            Literal["train", "valid", "test"], tyro.conf.Suppress
        ] = "train"

        data_cache_path: str | None = None
        """Where the index cache is written; defaults to ``<prefix>/cache``."""

        node_uses_local_storage: Annotated[bool, tyro.conf.Suppress] = False
        """Build caches (and download ``msc://`` indices) once per node rather
        than once globally."""

        seed: int = 42
        num_workers: Annotated[int, tyro.conf.Suppress] = 2

        fim_rate: Annotated[float, tyro.conf.Suppress] = 0.0
        """Probability of a fill-in-the-middle transform per document segment."""

        fim_spm_rate: Annotated[float, tyro.conf.Suppress] = 0.5
        """Probability that a FIM transform uses SPM rather than PSM order."""

        repeat: Annotated[bool, tyro.conf.Suppress] = True
        """Restart from the first sample after the last one; False stops."""

        document_masking: bool = False
        """Restart positions at every document in a sample, so attention stays
        within documents (a label still crosses into the next document, as in
        Megatron without ``eod_mask_loss``). False keeps one causal segment per
        sample, as lm-engine."""

        balance_window: int = 0
        """With ``document_masking``, the global micro-batches whose samples are
        regrouped so that every rank gets about the same attention cost in each
        micro-batch (``CostBalancedBatchSampler``, cost from ``sample_cost``).
        0 keeps the sample order. Checkpoints record each setup's windows, so a
        run resumed with a different DP degree, micro-batch size or
        balance_window sees the samples an uninterrupted run would: none twice,
        none skipped."""

        def __post_init__(self) -> None:
            BaseDataLoader.Config.__post_init__(self)
            if not self.data_paths:
                raise ValueError("data_paths must name at least one dataset prefix")
            if self.data_weights is not None and len(self.data_weights) != len(
                self.data_paths
            ):
                raise ValueError(
                    f"data_weights has {len(self.data_weights)} entries for "
                    f"{len(self.data_paths)} data_paths"
                )
            if self.sequence_length <= 0:
                raise ValueError("sequence_length must be positive")
            if self.num_samples is not None and self.num_samples <= 0:
                raise ValueError("num_samples must be positive")
            for name, rate in (
                ("fim_rate", self.fim_rate),
                ("fim_spm_rate", self.fim_spm_rate),
            ):
                if not 0.0 <= rate <= 1.0:
                    raise ValueError(f"{name} must be in [0, 1], got {rate}")
            if self.document_masking and self.fim_rate > 0:
                raise ValueError(
                    "document_masking takes document boundaries from the index, "
                    "which FIM moves; use one or the other"
                )
            if self.document_masking and self.max_num_documents is not None:
                raise ValueError(
                    "document_masking gives a varying number of documents per "
                    "sample; leave max_num_documents unset"
                )
            if self.balance_window < 0:
                raise ValueError("balance_window must be non-negative")
            if self.balance_window > 0 and not self.document_masking:
                raise ValueError(
                    "balance_window needs document_masking: without it every "
                    "sample costs the same"
                )

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        max_context_length: int,
        num_tokens_per_batch: int,
        num_train_tokens: int | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if config.sequence_length > max_context_length:
            raise ValueError(
                f"sequence_length ({config.sequence_length}) exceeds "
                f"max_context_length ({max_context_length})"
            )
        if num_tokens_per_batch % config.sequence_length != 0:
            raise ValueError(
                f"num_tokens_per_batch ({num_tokens_per_batch}) must be a multiple "
                f"of sequence_length ({config.sequence_length})"
            )
        self._micro_batch_size = num_tokens_per_batch // config.sequence_length
        # Each sample is one document segment.
        if (
            config.max_num_documents is not None
            and config.max_num_documents < self._micro_batch_size
        ):
            raise ValueError(
                f"max_num_documents ({config.max_num_documents}) is below the "
                f"{self._micro_batch_size} samples in each batch"
            )
        self.max_num_documents = config.max_num_documents

        if config.fim_rate > 0 and config.num_workers > 0:
            start_method = torch.multiprocessing.get_start_method()
            if start_method != "fork":
                try:
                    pickle.dumps(tokenizer)
                except Exception as e:
                    raise ValueError(
                        f"FIM with num_workers > 0 sends the tokenizer to worker "
                        f"processes, but {type(tokenizer).__qualname__} is not "
                        f"picklable under the {start_method!r} start method; set "
                        "num_workers=0"
                    ) from e

        self._config = config
        self._dp_world_size = dp_world_size
        self._dp_rank = dp_rank
        self._consumed_samples = 0
        # Balance segments since consumed_samples was last 0 (None: one, this setup's).
        self._segments: list[BalanceSegment] | None = None
        self._iterator: Iterator[TrainerBatch] | None = None

        if utils._HELPERS is None:
            utils.compile_helpers()

        num_samples = config.num_samples
        if num_samples is None:
            if num_train_tokens is None:
                raise ValueError(
                    "num_samples is unset and the trainer passed no "
                    "num_train_tokens to derive it from"
                )
            num_samples = (
                num_train_tokens + config.sequence_length - 1
            ) // config.sequence_length

        split_index = Split[config.split_name].value
        sizes = [0] * len(Split)
        sizes[split_index] = num_samples
        if config.data_weights is None:
            blend = list(config.data_paths)
        else:
            blend = [
                item
                for weight, path in zip(config.data_weights, config.data_paths)
                for item in (str(weight), path)
            ]

        self._dataset = build(
            sizes=sizes,
            sequence_length=config.sequence_length,
            tokenizer=tokenizer,
            node_uses_local_storage=config.node_uses_local_storage,
            random_seed=config.seed,
            blend=blend,
            split=config.split,
            path_to_cache=config.data_cache_path,
            fim_rate=config.fim_rate,
            fim_spm_rate=config.fim_spm_rate,
        )[split_index]
        if self._dataset is None:
            raise ValueError(
                f"split {config.split!r} gives the {config.split_name!r} split no data"
            )
        self._index_fingerprint = _fingerprint(self._dataset)

        self._samples_per_global_batch = self._micro_batch_size * dp_world_size
        # The sampler drops the last partial global batch.
        self._num_usable_samples = (
            len(self._dataset) // self._samples_per_global_batch
        ) * self._samples_per_global_batch
        if self._num_usable_samples == 0:
            raise ValueError(
                f"the {config.split_name!r} split has {len(self._dataset)} samples, "
                f"fewer than one global batch of {self._samples_per_global_batch}"
            )

    def sample_cost(self, idx: int) -> float:
        """Attention cost of sample ``idx`` with document masking: the sum of
        ``n**2`` over its document pieces of ``n`` tokens, to which causal
        attention FLOPs are proportional. The rest of the model costs the same
        on every rank, since every sample has ``sequence_length + 1`` tokens and
        every rank gets ``micro_batch_size`` samples, so it does not enter the
        balance and no exchange rate between the two is needed."""
        lengths = self._dataset.document_lengths(idx).astype(np.float64)
        return float(np.sum(lengths * lengths))

    def _batch_sampler(self) -> MegatronBatchSampler | CostBalancedBatchSampler:
        if self._config.balance_window > 0 or self._segments is not None:
            window, mbs, dp = self._setup()
            segments = self._segments or [BalanceSegment(0, 0, window, mbs, dp)]
            return self._sampler_for(segments, rank=self._dp_rank)
        return MegatronBatchSampler(
            total_samples=len(self._dataset),
            consumed_samples=self._consumed_samples,
            micro_batch_size=self._micro_batch_size,
            num_replicas=self._dp_world_size,
            rank=self._dp_rank,
        )

    def _batches(self) -> Iterator[TrainerBatch]:
        sequence_length = self._config.sequence_length
        # Without document masking every sample restarts at position 0: one
        # causal segment per sample.
        positions_T = torch.arange(sequence_length, dtype=torch.int64).repeat(
            self._micro_batch_size
        )
        if HAS_PIN_MEMORY:
            positions_T = positions_T.pin_memory()
        dataset = (
            _DocumentPositions(self._dataset)
            if self._config.document_masking
            else self._dataset
        )
        while True:
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_sampler=self._batch_sampler(),
                num_workers=self._config.num_workers,
                pin_memory=HAS_PIN_MEMORY,
            )
            for batch in dataloader:
                tokens_BS1 = batch["text"]
                input_T = tokens_BS1[:, :-1].flatten()
                labels_T = tokens_BS1[:, 1:].flatten()
                if self._config.document_masking:
                    positions_T = batch["positions"][:, :-1].flatten()
                # Counted when handed to the trainer (not when prefetched), so a
                # checkpoint resumes at the next unseen global batch.
                self._consumed_samples += self._samples_per_global_batch
                yield {
                    "input": input_T,
                    "labels": labels_T,
                    "positions": positions_T,
                    "padding_mask": torch.zeros_like(input_T, dtype=torch.bool),
                    "num_valid_tokens": labels_T.numel(),
                }
            if not self._config.repeat:
                return
            self._consumed_samples = 0
            self._segments = None

    def __iter__(self) -> Iterator[TrainerBatch]:
        if self._consumed_samples >= self._num_usable_samples:
            if not self._config.repeat:
                return iter(())
            self._consumed_samples = 0
            self._segments = None
        if self._iterator is None:
            self._iterator = self._batches()
        return self._iterator

    def _setup(self) -> tuple[int, int, int]:
        return self._config.balance_window, self._micro_batch_size, self._dp_world_size

    def _sampler_for(
        self, segments: list[BalanceSegment], rank: int
    ) -> CostBalancedBatchSampler:
        last = segments[-1]
        return CostBalancedBatchSampler(
            total_samples=len(self._dataset),
            consumed_samples=self._consumed_samples,
            micro_batch_size=last.micro_batch_size,
            num_replicas=last.num_replicas,
            rank=rank,
            window=last.window,
            cost=self.sample_cost,
            seed=self._config.seed,
            segments=segments,
        )

    def state_dict(self) -> dict[str, Any]:
        # Global, not per rank: every rank holds the same values, as in
        # lm-engine. The sampler record (setup, cost and the open window's served
        # samples) makes a resume exact under any DP degree, micro-batch size,
        # balance_window or cost: none twice, none skipped.
        window, mbs, dp = self._setup()
        segment = (self._segments or [BalanceSegment(0, 0, window, mbs, dp)])[-1]
        served: list[int] = []
        if segment.window > 0 or segment.first:
            if self._consumed_samples < self._num_usable_samples:
                served = self._sampler_for([segment], rank=0).served_in_open_window()
        return {
            "version": _STATE_VERSION,
            "consumed_samples": self._consumed_samples,
            "index_fingerprint": json.dumps(
                {
                    "index": self._index_fingerprint,
                    "sampler": {
                        "segment": segment.to_json(),
                        "cost": _BALANCE_COST if segment.window > 0 else None,
                        "served": served,
                    },
                }
            ),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not state_dict:
            return
        version = state_dict.get("version")
        if version == 2:
            index, saved = state_dict["index_fingerprint"], None
        elif version == _STATE_VERSION:
            parsed = json.loads(state_dict["index_fingerprint"])
            index, saved = parsed["index"], parsed["sampler"]
        else:
            raise ValueError(f"unsupported MegatronDataLoader state version {version}")
        if index != self._index_fingerprint:
            # e.g. training.steps or the global batch changed num_samples, which
            # reshuffles the index: consumed_samples then points into a new
            # sample order, so some data repeats and some is skipped.
            logger.warning(
                "MegatronDataLoader: the sample index differs from the "
                "checkpoint's (data_paths, data_weights, split, seed, or "
                "num_samples changed), so resuming at sample "
                f"{state_dict['consumed_samples']} follows a different sample "
                "order"
            )
        self.close()
        self._consumed_samples = state_dict["consumed_samples"]
        self._segments = None
        if self._consumed_samples >= self._num_usable_samples:
            return  # the next iteration starts the data over
        window, mbs, dp = self._setup()
        if saved is None:
            if window > 0:
                logger.warning(
                    "MegatronDataLoader: the checkpoint (state version 2) does not "
                    "record the setup it balanced with; resuming assumes the same DP "
                    "degree, micro-batch size and balance_window. If any changed, "
                    "some samples of the interrupted balance window repeat and some "
                    "are skipped."
                )
            return
        segment = BalanceSegment.from_json(saved["segment"])
        cost = _BALANCE_COST if window > 0 else None
        past_first = self._consumed_samples - segment.start_consumed >= len(
            segment.first
        )
        if window == 0 and segment.window == 0 and past_first:
            return  # in order before and after: the plain sampler continues exactly
        if (segment.window, segment.micro_batch_size, segment.num_replicas) == (
            window,
            mbs,
            dp,
        ) and saved["cost"] == cost:
            # Same setup and cost: the open window rebuilds as it was.
            plain_from_start = segment == BalanceSegment(0, 0, 0, mbs, dp)
            self._segments = None if plain_from_start else [segment]
        else:
            # Finish the open window from the samples the checkpoint recorded as
            # served, then continue with this setup.
            at_resume = self._sampler_for([segment], rank=0)
            self._segments = at_resume.resume_segments(
                window, mbs, dp, served=saved["served"]
            )[-1:]

    def close(self) -> None:
        # Dropping the generator releases its DataLoader and worker processes.
        self._iterator = None
