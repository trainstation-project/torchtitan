# Copyright (c) 2026, trainstation team
# The following code is copied from https://github.com/open-lm-engine/lm-engine

# **************************************************
# Copyright (c) 2026, Mayank Mishra
# **************************************************

from __future__ import annotations

from collections.abc import Callable, Iterator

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

    Windows start at multiples of ``window`` global micro-batches, so a run
    resumed at ``consumed_samples`` rebuilds its window and skips the
    micro-batches already consumed.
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
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        self.global_batch = micro_batch_size * num_replicas
        # The last partial global batch drops, as in MegatronBatchSampler.
        self.total_samples = (total_samples // self.global_batch) * self.global_batch
        if not 0 <= consumed_samples < self.total_samples:
            raise ValueError(
                f"consumed_samples {consumed_samples} is outside the "
                f"{self.total_samples} usable samples"
            )
        if consumed_samples % self.global_batch:
            raise ValueError(
                f"consumed_samples {consumed_samples} is not a multiple of the "
                f"global batch {self.global_batch}"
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

    def window_micro_batches(self, window_start: int) -> list[list[list[int]]]:
        """The micro-batches of the window starting at sample ``window_start``,
        in training order: per micro-batch, the sample indices of each replica."""
        end = min(window_start + self.window * self.global_batch, self.total_samples)
        indices = np.arange(window_start, end)
        costs = np.array([self.cost(int(i)) for i in indices], dtype=np.float64)
        # Heaviest first; ties keep sample order, so every replica agrees.
        indices = indices[np.argsort(-costs, kind="stable")]
        costs = np.sort(costs, kind="stable")[::-1]
        micro_batches = []
        for start in range(0, len(indices), self.global_batch):
            assigned: list[list[int]] = [[] for _ in range(self.num_replicas)]
            totals = [0.0] * self.num_replicas
            for idx, c in zip(
                indices[start : start + self.global_batch],
                costs[start : start + self.global_batch],
            ):
                replica = min(
                    (
                        r
                        for r in range(self.num_replicas)
                        if len(assigned[r]) < self.micro_batch_size
                    ),
                    key=lambda r: (totals[r], r),
                )
                assigned[replica].append(int(idx))
                totals[replica] += c
            micro_batches.append(assigned)
        order = np.random.default_rng([self.seed, window_start]).permutation(
            len(micro_batches)
        )
        return [micro_batches[i] for i in order]

    def __iter__(self) -> Iterator[list[int]]:
        window_samples = self.window * self.global_batch
        window_start = (self.consumed_samples // window_samples) * window_samples
        skip = (self.consumed_samples - window_start) // self.global_batch
        for start in range(window_start, self.total_samples, window_samples):
            for micro_batch in self.window_micro_batches(start)[skip:]:
                yield micro_batch[self.rank]
            skip = 0
