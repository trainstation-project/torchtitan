# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (c) 2026, trainstation team
# The following code is copied from https://github.com/open-lm-engine/lm-engine

# **************************************************
# Copyright (c) 2026, Mayank Mishra
# **************************************************

from __future__ import annotations

import os

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

import numpy as np


class MegatronBatchSampler:
    def __init__(
        self,
        total_samples: int,
        consumed_samples: int,
        micro_batch_size: int,
        num_replicas: int,
        rank: int,
        drop_last: bool = True,
    ) -> MegatronBatchSampler:
        self.total_samples = total_samples
        self.consumed_samples = consumed_samples
        self.micro_batch_size = micro_batch_size
        self.drop_last = drop_last
        self.num_replicas = num_replicas
        self.rank = rank
        self.micro_batch_times_num_replicas = self.micro_batch_size * self.num_replicas

        # Sanity checks.
        assert self.total_samples > 0, "no sample to consume: {}".format(
            self.total_samples
        )
        assert (
            self.consumed_samples < self.total_samples
        ), "no samples left to consume: {}, {}".format(
            self.consumed_samples, self.total_samples
        )
        assert self.micro_batch_size > 0

    def __len__(self) -> int:
        return self.total_samples

    def _get_start_end_idx(self) -> tuple[int, int]:
        start_idx = self.rank * self.micro_batch_size
        end_idx = start_idx + self.micro_batch_size
        return start_idx, end_idx

    def __iter__(self):
        batch = []
        # Last batch will be dropped if drop_last is not set False
        for idx in range(self.consumed_samples, self.total_samples):
            batch.append(idx)
            if len(batch) == self.micro_batch_times_num_replicas:
                start_idx, end_idx = self._get_start_end_idx()
                yield batch[start_idx:end_idx]
                batch = []

        # Check the last partial batch and see drop_last is set
        if len(batch) > 0 and not self.drop_last:
            start_idx, end_idx = self._get_start_end_idx()
            yield batch[start_idx:end_idx]


@dataclass(frozen=True)
class BalanceSegment:
    """The sampling setup used from ``start_consumed`` global samples on.

    Its windows: ``first`` (the samples a previous setup's interrupted window
    had not served, padded with the next samples to whole global micro-batches;
    empty for the first segment), then windows of ``window`` global
    micro-batches of consecutive samples from ``anchor``. ``window`` 0 means no
    balancing: samples in order, one global micro-batch per window, as
    ``MegatronBatchSampler``.
    """

    start_consumed: int
    anchor: int
    window: int
    micro_batch_size: int
    num_replicas: int
    first: tuple[int, ...] = ()

    @property
    def global_batch(self) -> int:
        return self.micro_batch_size * self.num_replicas

    def to_json(self) -> dict:
        return {**asdict(self), "first": list(self.first)}

    @staticmethod
    def from_json(d: dict) -> "BalanceSegment":
        return BalanceSegment(
            start_consumed=int(d["start_consumed"]),
            anchor=int(d["anchor"]),
            window=int(d["window"]),
            micro_batch_size=int(d["micro_batch_size"]),
            num_replicas=int(d["num_replicas"]),
            first=tuple(int(i) for i in d["first"]),
        )


class CostBalancedBatchSampler:
    """``MegatronBatchSampler``'s samples, regrouped so that each micro-batch
    costs about the same on every replica.

    Every replica waits for the slowest one in each micro-batch (FSDP gathers
    and reduces per layer), and attention cost grows with document length
    squared. The samples of ``window`` consecutive global micro-batches are
    sorted by ``cost(idx)``, heaviest first, and cut into micro-batches of
    neighboring cost; within one, each sample goes to the replica with the
    lowest total that still has room. The window's micro-batches are then put
    in an order drawn from ``seed`` and the window, so a step's micro-batches
    still mix expensive and cheap samples. Only the order changes: a window
    holds the same samples as without balancing.

    A window's consumed micro-batches are a cost-sorted subset of it, not its
    first samples, so resuming needs the setup each window was balanced with.
    ``segments`` records it (``BalanceSegment``, one per change of ``window``,
    micro-batch size or replica count; see ``resume_segments``); by default one
    segment with windows at multiples of ``window`` global micro-batches. A run
    resumed at ``consumed_samples`` rebuilds its window and skips the
    micro-batches already consumed, so it sees the samples a run without the
    interruption would have, none twice and none skipped.
    """

    def __init__(
        self,
        *,
        total_samples: int,
        consumed_samples: int,
        micro_batch_size: int,
        num_replicas: int,
        rank: int,
        window: int,
        cost: Callable[[int], float],
        seed: int,
        segments: list[BalanceSegment] | None = None,
    ) -> None:
        if window < 0:
            raise ValueError(f"window must be non-negative, got {window}")
        self.global_batch = micro_batch_size * num_replicas
        # The last partial global batch drops, as in MegatronBatchSampler.
        self.total_samples = (total_samples // self.global_batch) * self.global_batch
        if not 0 <= consumed_samples < self.total_samples:
            raise ValueError(
                f"consumed_samples {consumed_samples} is outside the "
                f"{self.total_samples} usable samples"
            )
        self.segments = segments or [
            BalanceSegment(0, 0, window, micro_batch_size, num_replicas)
        ]
        last = self.segments[-1]
        if (last.window, last.micro_batch_size, last.num_replicas) != (
            window,
            micro_batch_size,
            num_replicas,
        ):
            raise ValueError("the last balance segment must match this sampler's setup")
        if (consumed_samples - last.start_consumed) % self.global_batch:
            raise ValueError(
                f"consumed_samples {consumed_samples} is not a whole number of "
                f"global batches of {self.global_batch} into its balance segment"
            )
        self.consumed_samples = consumed_samples
        self.micro_batch_size = micro_batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.window = window
        self.cost = cost
        self.seed = seed

    def __len__(self) -> int:
        return self.total_samples

    def _windows(self, seg: BalanceSegment):
        """(samples, region start, region end, shuffle key) of each window of
        ``seg``, in order. The carried-over ``first`` window has no region of
        its own: (anchor, anchor)."""
        g = seg.global_batch
        if seg.first:
            first = np.array(seg.first, dtype=np.int64)
            yield first, seg.anchor, seg.anchor, [self.seed, 1, seg.start_consumed]
        start = seg.anchor
        while start + g <= self.total_samples:
            span = max(seg.window, 1) * g
            end = start + min(span, (self.total_samples - start) // g * g)
            # The first segment's key is [seed, window start], as before segments existed.
            yield np.arange(start, end), start, end, [self.seed, start]
            start = end

    def _balance(
        self, indices: np.ndarray, key, seg: BalanceSegment
    ) -> list[list[list[int]]]:
        """The window's micro-batches in training order: per micro-batch, each replica's samples."""
        g = seg.global_batch
        if seg.window == 0:
            # In order, each replica a contiguous slice, as MegatronBatchSampler.
            mbs = seg.micro_batch_size
            return [
                [
                    [int(i) for i in indices[b + r * mbs : b + (r + 1) * mbs]]
                    for r in range(seg.num_replicas)
                ]
                for b in range(0, len(indices), g)
            ]
        costs = np.array([self.cost(int(i)) for i in indices], dtype=np.float64)
        # Heaviest first; ties keep sample order, so every replica agrees.
        order = np.argsort(-costs, kind="stable")
        indices, costs = indices[order], costs[order]
        micro_batches = []
        for start in range(0, len(indices), g):
            assigned: list[list[int]] = [[] for _ in range(seg.num_replicas)]
            totals = [0.0] * seg.num_replicas
            for idx, c in zip(indices[start : start + g], costs[start : start + g]):
                replica = min(
                    (
                        r
                        for r in range(seg.num_replicas)
                        if len(assigned[r]) < seg.micro_batch_size
                    ),
                    key=lambda r: (totals[r], r),
                )
                assigned[replica].append(int(idx))
                totals[replica] += c
            micro_batches.append(assigned)
        perm = np.random.default_rng(key).permutation(len(micro_batches))
        ordered = [micro_batches[i] for i in perm]
        if (
            os.environ.get("TT_BALANCE_ROTATE_REPLICAS", "1") == "1"
            and seg.num_replicas >= 4
        ):
            # Within a micro-batch the heaviest sample goes to replica 0, the next to
            # replica 1, ...: without this, the same replicas (the same nodes) get the
            # heaviest tier of every micro-batch and finish a step last. Rotating the
            # assignment by a different amount per micro-batch spreads the tiers; every
            # micro-batch keeps its samples (TT_BALANCE_ROTATE_REPLICAS=0 turns it off).
            n = seg.num_replicas
            stride = n // 4 + 1
            ordered = [
                mb[(p * stride) % n :] + mb[: (p * stride) % n]
                for p, mb in enumerate(ordered)
            ]
        return ordered

    def window_micro_batches(self, window_start: int) -> list[list[list[int]]]:
        """The micro-batches of the first segment's window starting at sample
        ``window_start``, in training order."""
        seg = self.segments[0]
        end = min(window_start + seg.window * seg.global_batch, self.total_samples)
        return self._balance(
            np.arange(window_start, end), [self.seed, window_start], seg
        )

    def __iter__(self) -> Iterator[list[int]]:
        seg = self.segments[-1]
        skip = self.consumed_samples - seg.start_consumed
        for indices, _, _, key in self._windows(seg):
            if skip >= len(indices):
                skip -= len(indices)
                continue
            for micro_batch in self._balance(indices, key, seg)[
                skip // seg.global_batch :
            ]:
                yield micro_batch[self.rank]
            skip = 0

    def _open_window(self):
        """(samples, region start, region end, shuffle key, samples already
        served from it) of the window holding the next sample to serve; None
        past the last window."""
        seg = self.segments[-1]
        skip = self.consumed_samples - seg.start_consumed
        for indices, start, end, key in self._windows(seg):
            if skip < len(indices):
                return indices, start, end, key, skip
            skip -= len(indices)
        return None

    def served_in_open_window(self) -> list[int]:
        """The samples of the open window already served, sorted: what a
        checkpoint records so that a resume with any setup or cost is exact."""
        open_window = self._open_window()
        if open_window is None:
            return []
        indices, _, _, key, skip = open_window
        seg = self.segments[-1]
        done = self._balance(indices, key, seg)[: skip // seg.global_batch]
        return sorted(i for mb in done for replica in mb for i in replica)

    def resume_segments(
        self,
        window: int,
        micro_batch_size: int,
        num_replicas: int,
        served: list[int] | None = None,
    ) -> list[BalanceSegment]:
        """The segments for resuming at ``consumed_samples`` with another setup
        (``window`` 0: no balancing) or another cost: the open window's samples
        not served yet, padded with the next samples to whole new global
        micro-batches, then windows of the new setup.

        ``served`` is the open window's served samples as a checkpoint recorded
        them (``served_in_open_window``); without it they are rebuilt, which is
        right only if this sampler's setup and cost are the ones the window was
        balanced with.
        """
        seg = self.segments[-1]
        same = (seg.window, seg.micro_batch_size, seg.num_replicas) == (
            window,
            micro_batch_size,
            num_replicas,
        )
        if same and served is None:
            return self.segments
        left: list[int] = []
        open_window = self._open_window()
        if open_window is None:  # past the last window: nothing left of it
            resume_at = self.total_samples
        else:
            indices, start, end, _, skip = open_window
            done = set(served if served is not None else self.served_in_open_window())
            if skip or start == end:  # mid-window, or the carried-over window
                left = [int(i) for i in indices if int(i) not in done]
                resume_at = end
            else:  # at the start of a regular window: begin the new windows there
                resume_at = start
        g = micro_batch_size * num_replicas
        pad = (-len(left)) % g if left else 0
        first = tuple(left) + tuple(range(resume_at, resume_at + pad))
        return self.segments + [
            BalanceSegment(
                self.consumed_samples,
                resume_at + pad,
                window,
                micro_batch_size,
                num_replicas,
                first,
            )
        ]
