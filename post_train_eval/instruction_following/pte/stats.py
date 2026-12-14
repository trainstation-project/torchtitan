# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Aggregate per-sample scores into a reported number with uncertainty.

Every metric is a ratio sum(num) / sum(den) over [num_items, num_samples] arrays:
prompt-level accuracy has den = 1, instruction-level accuracy has num = instructions
followed and den = instructions in the prompt. We report:
  * mean      -- the ratio over all items and samples (avg@k for prompt-level metrics)
  * ci95      -- two-level bootstrap (resample items, then samples within each item)
  * run_std   -- std across the k "runs" formed by sample index j
All metrics in one call share the same bootstrap resamples, so a derived metric such as the
mean of several metrics gets a valid CI.
"""

import numpy as np

NUM_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0
_CHUNK = 500  # bootstrap resamples per chunk, to bound memory on large benchmarks


def summarize_ratios(
    metrics: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    means_of: dict[str, list[str]] | None = None,
) -> dict:
    shapes = {num.shape for num, den in metrics.values()} | {
        den.shape for num, den in metrics.values()
    }
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(
            f"all arrays must share one [num_items, num_samples] shape, got {shapes}"
        )
    num_items, num_samples = next(iter(shapes))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = {name: [] for name in metrics}
    for _ in range(NUM_BOOTSTRAP // _CHUNK):
        item_idx = rng.integers(0, num_items, size=(_CHUNK, num_items))[..., None]
        sample_idx = rng.integers(0, num_samples, size=(_CHUNK, num_items, num_samples))
        for name, (num, den) in metrics.items():
            boot[name].append(
                num[item_idx, sample_idx].sum(axis=(1, 2))
                / den[item_idx, sample_idx].sum(axis=(1, 2))
            )
    boot = {name: np.concatenate(b) for name, b in boot.items()}

    out = {}
    for name, (num, den) in metrics.items():
        per_run = num.sum(axis=0) / den.sum(axis=0)
        out[name] = {
            "mean": float(num.sum() / den.sum()),
            "ci95": [
                float(np.percentile(boot[name], 2.5)),
                float(np.percentile(boot[name], 97.5)),
            ],
            "run_std": float(per_run.std(ddof=1)) if num_samples > 1 else None,
            "per_run": per_run.tolist(),
            "num_items": num_items,
            "num_samples": num_samples,
        }
    for name, parts in (means_of or {}).items():
        b = np.mean([boot[p] for p in parts], axis=0)
        out[name] = {
            "mean": float(np.mean([out[p]["mean"] for p in parts])),
            "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "of": parts,
        }
    return out
