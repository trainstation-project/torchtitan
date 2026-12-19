# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Megatron data port. The indexed-dataset, blend-parsing and builder tests are
ported from lm-engine's ``tests/megatron_data_test.py`` and
``tests/blended_megatron_dataset_builder_test.py``. No process group is
initialized here, so the code takes its single-process (rank 0) paths."""

import json
import logging
import os
import pathlib
import pickle
import shutil
import tempfile

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.data.megatron import (
    BalanceSegment,
    build,
    compile_helpers,
    CostBalancedBatchSampler,
    MegatronBatchSampler,
    MegatronDataLoader,
    MMapIndexedDataset,
    MMapIndexedDatasetBuilder,
)
from torchtitan.components.data.megatron.bin import get_bin_path
from torchtitan.components.data.megatron.blended_dataset import BlendedDataset
from torchtitan.components.data.megatron.builder import (
    _get_blend_from_list,
    _get_num_samples_per_prefix,
    _get_sizes_for_blend,
    _resolve_idx_path,
)
from torchtitan.components.data.megatron.concatenated_dataset import ConcatenatedDataset
from torchtitan.components.data.megatron.gpt_dataset import GPTDataset
from torchtitan.components.data.megatron.indexed_dataset import get_idx_path
from torchtitan.components.data.megatron.utils import normalize

_DOC_STRIDE = 1000


@pytest.fixture(scope="module", autouse=True)
def _helpers():
    compile_helpers()


def _write(prefix: str, documents: list[np.ndarray]) -> None:
    builder = MMapIndexedDatasetBuilder(get_bin_path(prefix))
    for document in documents:
        builder.add_item(torch.tensor(document))
        builder.end_document()
    builder.finalize(get_idx_path(prefix))


def _repeated(num_documents: int, document: np.ndarray) -> list[np.ndarray]:
    return [document] * num_documents


def _numbered_documents(num_documents: int, length: int) -> list[np.ndarray]:
    """Document ``d`` holds ``d * _DOC_STRIDE + [0, length)``: every token names
    its document and position."""
    return [
        np.arange(length, dtype=np.int64) + d * _DOC_STRIDE
        for d in range(num_documents)
    ]


# ------------------------------------------------ indexed dataset (lm-engine)


def test_megatron_dataset_builder(tmp_path) -> None:
    prefix = str(tmp_path / "file")
    document = np.array([1, 2])
    _write(prefix, _repeated(1000, document))

    assert os.path.exists(get_bin_path(prefix))
    assert os.path.exists(get_idx_path(prefix))

    dataset = MMapIndexedDataset(prefix)
    assert len(dataset) == 1000
    for item in dataset:
        assert (item == document).all()


def test_megatron_dataset_merge(tmp_path) -> None:
    prefix1, prefix2 = str(tmp_path / "file1"), str(tmp_path / "file2")
    document1, document2 = np.array([1, 2]), np.array([3, 4, 5])
    _write(prefix1, _repeated(1000, document1))
    _write(prefix2, _repeated(2000, document2))

    prefix_merged = str(tmp_path / "merged")
    builder = MMapIndexedDatasetBuilder(get_bin_path(prefix_merged))
    builder.add_index(prefix1)
    builder.add_index(prefix2)
    builder.finalize(get_idx_path(prefix_merged))

    dataset = MMapIndexedDataset(prefix_merged)
    assert len(dataset) == 3000
    for i, item in enumerate(dataset):
        assert (item == (document1 if i < 1000 else document2)).all()


# ------------------------------------------------ builder (lm-engine)


@pytest.mark.parametrize(
    "blend, expected_prefixes, expected_weights",
    [
        (["path1"], ["path1"], None),
        (["path1", "path2"], ["path1", "path2"], None),
        (["path1", "path2", "path3"], ["path1", "path2", "path3"], None),
        (["  path1  ", "  path2  "], ["path1", "path2"], None),
        (["30", "path1", "70", "path2"], ["path1", "path2"], [30.0, 70.0]),
        (["30", " path1 ", "70", " path2 "], ["path1", "path2"], [30.0, 70.0]),
    ],
)
def test_get_blend_from_list(blend, expected_prefixes, expected_weights) -> None:
    prefixes, weights = _get_blend_from_list(blend)
    assert prefixes == expected_prefixes
    assert weights == expected_weights


def test_get_sizes_for_blend() -> None:
    sizes_per_dataset = _get_sizes_for_blend([0.5, 0.5], [100, 10, 0])
    expected = [int(np.ceil(100 * 0.5 * 1.005)), int(np.ceil(10 * 0.5 * 1.005)), 0]
    assert sizes_per_dataset == [expected, expected]


def test_resolve_idx_path_returns_none_for_local_prefix() -> None:
    assert (
        _resolve_idx_path(
            "/some/local/path", node_uses_local_storage=False, path_to_cache=None
        )
        is None
    )


def test_get_num_samples_per_prefix(tmp_path) -> None:
    prefix1, prefix2 = str(tmp_path / "dataset1"), str(tmp_path / "dataset2")
    _write(prefix1, _repeated(200, np.arange(8)))
    _write(prefix2, _repeated(400, np.arange(8)))

    assert _get_num_samples_per_prefix(
        [prefix1, prefix2], node_uses_local_storage=False, path_to_cache=None
    ) == [200, 400]


def _build_two(tmp_path, blend_of) -> tuple:
    prefix1, prefix2 = str(tmp_path / "dataset1"), str(tmp_path / "dataset2")
    _write(prefix1, _repeated(200, np.arange(8)))
    _write(prefix2, _repeated(400, np.arange(8)))
    return build(
        sizes=[50, 0, 0],
        sequence_length=4,
        blend=blend_of(prefix1, prefix2),
        split="100,0,0",
        path_to_cache=str(tmp_path / "cache"),
        tokenizer=None,
        node_uses_local_storage=False,
        random_seed=1234,
    )


def test_build_with_unweighted_blend_is_concatenated_by_num_samples(
    tmp_path,
) -> None:
    train, valid, test = _build_two(tmp_path, lambda p1, p2: [p1, p2])

    assert valid is None and test is None
    assert isinstance(train, ConcatenatedDataset)
    weights = normalize([200, 400])
    expected_sizes = [sizes[0] for sizes in _get_sizes_for_blend(weights, [50])]
    assert [len(dataset) for dataset in train.datasets] == expected_sizes
    assert len(train) == sum(expected_sizes)


def test_build_with_explicitly_weighted_blend_uses_blended_dataset(tmp_path) -> None:
    train, valid, test = _build_two(tmp_path, lambda p1, p2: ["30", p1, "70", p2])

    assert valid is None and test is None
    assert isinstance(train, BlendedDataset)
    assert train.weights == normalize([30.0, 70.0])


# ------------------------------------------------ GPTDataset


def _build_gpt(tmp_path, *, num_samples: int, sequence_length: int, seed: int = 1):
    prefix = str(tmp_path / "numbered")
    if not os.path.exists(get_idx_path(prefix)):
        _write(prefix, _numbered_documents(num_documents=40, length=7))
    (dataset, _, _) = build(
        sizes=[num_samples, 0, 0],
        sequence_length=sequence_length,
        blend=[prefix],
        split="100,0,0",
        path_to_cache=str(tmp_path / "cache"),
        tokenizer=None,
        node_uses_local_storage=False,
        random_seed=seed,
    )
    return dataset


def test_gpt_samples_are_contiguous_windows_over_documents(tmp_path) -> None:
    dataset = _build_gpt(tmp_path, num_samples=30, sequence_length=10)
    assert isinstance(dataset, GPTDataset)
    assert len(dataset) >= 30

    for i in range(len(dataset)):
        text = dataset[i]["text"]
        assert text.shape == (11,)
        # Within a document tokens step by 1; a new document starts at position 0.
        for prev, token in zip(text[:-1], text[1:]):
            assert token == prev + 1 or token % _DOC_STRIDE == 0


def test_gpt_index_cache_is_reused(tmp_path) -> None:
    first = _build_gpt(tmp_path, num_samples=30, sequence_length=10)
    cache_files = sorted(os.listdir(tmp_path / "cache"))
    assert any(name.endswith("-GPTDataset-shuffle_index.npy") for name in cache_files)

    second = _build_gpt(tmp_path, num_samples=30, sequence_length=10)
    assert sorted(os.listdir(tmp_path / "cache")) == cache_files
    np.testing.assert_array_equal(first.shuffle_index, second.shuffle_index)
    np.testing.assert_array_equal(first.sample_index, second.sample_index)


class _UnpicklableTokenizer:
    def __init__(self) -> None:
        self.hook = lambda: None


def test_gpt_dataset_without_fim_pickles_with_unpicklable_tokenizer(tmp_path) -> None:
    # DataLoader workers started with spawn/forkserver pickle the dataset.
    prefix = str(tmp_path / "numbered")
    _write(prefix, _numbered_documents(num_documents=40, length=7))
    (dataset, _, _) = build(
        sizes=[10, 0, 0],
        sequence_length=10,
        blend=[prefix],
        split="100,0,0",
        path_to_cache=str(tmp_path / "cache"),
        tokenizer=_UnpicklableTokenizer(),
        node_uses_local_storage=False,
        random_seed=1,
    )
    restored = pickle.loads(pickle.dumps(dataset))
    np.testing.assert_array_equal(restored[0]["text"], dataset[0]["text"])


# ------------------------------------------------ sampler


def test_sampler_shards_disjoint_global_batches() -> None:
    per_rank = [
        list(
            MegatronBatchSampler(
                total_samples=20,
                consumed_samples=0,
                micro_batch_size=3,
                num_replicas=2,
                rank=rank,
            )
        )
        for rank in range(2)
    ]
    # 20 samples, global batch 6 -> 3 full batches; the last 2 samples drop.
    assert per_rank[0] == [[0, 1, 2], [6, 7, 8], [12, 13, 14]]
    assert per_rank[1] == [[3, 4, 5], [9, 10, 11], [15, 16, 17]]


def test_sampler_resumes_from_consumed_samples() -> None:
    resumed = MegatronBatchSampler(
        total_samples=20, consumed_samples=6, micro_batch_size=3, num_replicas=2, rank=1
    )
    assert list(resumed) == [[9, 10, 11], [15, 16, 17]]


# ------------------------------------------------ MegatronDataLoader


def _loader(
    tmp_path,
    *,
    dp_world_size=1,
    dp_rank=0,
    max_context_length=8,
    num_tokens_per_batch=16,
    num_train_tokens=None,
    **overrides,
) -> MegatronDataLoader:
    prefix = str(tmp_path / "numbered")
    if not os.path.exists(get_idx_path(prefix)):
        _write(prefix, _numbered_documents(num_documents=40, length=7))
    fields = dict(
        data_paths=[prefix],
        sequence_length=8,
        num_samples=24,
        split="100,0,0",
        data_cache_path=str(tmp_path / "cache"),
        num_workers=0,
    )
    fields.update(overrides)
    return MegatronDataLoader.Config(**fields).build(
        dp_world_size=dp_world_size,
        dp_rank=dp_rank,
        tokenizer=None,
        max_context_length=max_context_length,
        num_tokens_per_batch=num_tokens_per_batch,
        num_train_tokens=num_train_tokens,
    )


def test_loader_derives_num_samples_from_train_tokens(tmp_path) -> None:
    # One epoch of the 40 numbered documents holds fewer than 100 samples, so
    # the index must span more epochs to cover the derived 100.
    one_epoch = len(_loader(tmp_path)._dataset)
    assert one_epoch < 100
    derived = _loader(tmp_path, num_samples=None, num_train_tokens=100 * 8)
    assert len(derived._dataset) >= 100


def test_loader_requires_num_samples_or_train_tokens(tmp_path) -> None:
    with pytest.raises(ValueError, match="num_train_tokens"):
        _loader(tmp_path, num_samples=None)


def test_loader_yields_flat_trainer_batches(tmp_path) -> None:
    loader = _loader(tmp_path)
    batch = next(iter(loader))

    assert set(batch) == {
        "input",
        "labels",
        "positions",
        "padding_mask",
        "num_valid_tokens",
    }
    for key in ("input", "labels", "positions", "padding_mask"):
        assert batch[key].shape == (16,)
    # Labels are the inputs shifted by one within each sample.
    sample0 = loader._dataset[0]["text"]
    np.testing.assert_array_equal(batch["input"][:8].numpy(), sample0[:-1])
    np.testing.assert_array_equal(batch["labels"][:8].numpy(), sample0[1:])
    assert batch["positions"].tolist() == list(range(8)) * 2
    assert not batch["padding_mask"].any()
    assert batch["num_valid_tokens"] == 16


def test_loader_state_dict_resumes_at_next_batch(tmp_path) -> None:
    loader = _loader(tmp_path)
    iterator = iter(loader)
    for _ in range(3):
        next(iterator)
    state = loader.state_dict()
    expected = next(iterator)

    resumed = _loader(tmp_path)
    resumed.load_state_dict(state)
    actual = next(iter(resumed))
    torch.testing.assert_close(actual["input"], expected["input"])


def test_loader_without_repeat_stops(tmp_path) -> None:
    loader = _loader(tmp_path, repeat=False)
    batches = list(loader)
    # 2 samples per batch over the dataset's full global batches.
    assert len(batches) == len(loader._dataset) // 2
    assert list(loader) == []


def test_loader_ranks_read_disjoint_samples(tmp_path) -> None:
    rank0 = next(iter(_loader(tmp_path, dp_world_size=2, dp_rank=0)))
    rank1 = next(iter(_loader(tmp_path, dp_world_size=2, dp_rank=1)))
    assert not torch.equal(rank0["input"], rank1["input"])


def test_loader_rejects_indivisible_batch(tmp_path) -> None:
    with pytest.raises(ValueError):
        MegatronDataLoader.Config(
            data_paths=[str(tmp_path / "x")], sequence_length=8, num_samples=4
        ).build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=8,
            num_tokens_per_batch=12,
        )


def test_loader_config_validation() -> None:
    with pytest.raises(ValueError):
        MegatronDataLoader.Config(
            data_paths=["a", "b"], data_weights=[1.0], sequence_length=8, num_samples=4
        )
    with pytest.raises(ValueError):
        MegatronDataLoader.Config(
            data_paths=["a"], sequence_length=8, num_samples=4, fim_rate=1.5
        )


def _document_ids(tokens: torch.Tensor) -> set[int]:
    return set((tokens // _DOC_STRIDE).tolist())


def test_loader_weighted_blend_uses_blended_dataset(tmp_path) -> None:
    other = str(tmp_path / "other")
    _write(other, _numbered_documents(num_documents=40, length=7))
    loader = _loader(
        tmp_path,
        data_paths=[str(tmp_path / "numbered"), other],
        data_weights=[0.3, 0.7],
    )
    assert isinstance(loader._dataset, BlendedDataset)
    assert loader._dataset.weights == normalize([0.3, 0.7])
    assert next(iter(loader))["input"].shape == (16,)


def test_loader_valid_split_is_disjoint_from_train(tmp_path) -> None:
    def all_documents(split_name: str) -> set[int]:
        loader = _loader(
            tmp_path,
            split="50,50,0",
            split_name=split_name,
            num_samples=8,
            repeat=False,
        )
        return set().union(*(_document_ids(b["input"]) for b in loader))

    train, valid = all_documents("train"), all_documents("valid")
    assert train and valid
    # Splits partition the documents (split by sequence; one sequence per document).
    assert train.isdisjoint(valid)
    assert max(train) < min(valid)


def test_loader_empty_split_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="split no data"):
        _loader(tmp_path, split="100,0,0", split_name="valid")


def test_loader_repeat_wraps_to_first_batch(tmp_path) -> None:
    loader = _loader(tmp_path)
    num_batches = len(loader._dataset) // 2
    iterator = iter(loader)
    first = next(iterator)
    for _ in range(num_batches - 1):
        next(iterator)
    wrapped = next(iterator)

    torch.testing.assert_close(wrapped["input"], first["input"])
    assert loader.state_dict()["consumed_samples"] == 2


def test_loader_state_dict_is_global(tmp_path) -> None:
    rank0 = _loader(tmp_path, dp_world_size=2, dp_rank=0)
    rank1 = _loader(tmp_path, dp_world_size=2, dp_rank=1)
    next(iter(rank0))
    next(iter(rank1))
    state = rank1.state_dict()
    # Every rank holds the same state, keyed the same way.
    assert state == rank0.state_dict()
    assert state == {
        "version": 3,
        # One global batch is 2 samples on each of 2 ranks.
        "consumed_samples": 4,
        "index_fingerprint": json.dumps(
            {
                "index": rank1._dataset.unique_description_hash,
                # Plain order (window 0), 2 samples on each of 2 ranks.
                "sampler": {
                    "segment": BalanceSegment(0, 0, 0, 2, 2).to_json(),
                    "cost": None,
                    "served": [],
                },
            }
        ),
    }


def test_loader_warns_on_version_2_state_with_balancing(tmp_path, caplog) -> None:
    loader = _loader(tmp_path, document_masking=True, balance_window=2)
    with caplog.at_level("WARNING"):
        loader.load_state_dict(
            {
                "version": 2,
                "consumed_samples": 4,
                "index_fingerprint": loader._dataset.unique_description_hash,
            }
        )
    assert "does not record the setup it balanced with" in caplog.text


def test_loader_loads_version_2_state(tmp_path) -> None:
    loader = _loader(tmp_path, dp_world_size=2, dp_rank=0)
    loader.load_state_dict(
        {
            "version": 2,
            "consumed_samples": 4,
            "index_fingerprint": loader._dataset.unique_description_hash,
        }
    )
    assert loader._consumed_samples == 4


def _global_batches(loaders: list[MegatronDataLoader], num_steps: int):
    """The global sample stream: each step concatenates every rank's batch."""
    iterators = [iter(loader) for loader in loaders]
    return [
        torch.cat([next(it)["input"] for it in iterators]) for _ in range(num_steps)
    ]


@pytest.mark.parametrize("dp_world_size", [1, 4])
def test_loader_resumes_with_different_dp_degree(tmp_path, dp_world_size) -> None:
    """Resuming on a different DP degree at the same global batch (4 samples)
    continues the same global sample stream, as in lm-engine."""
    reference = _global_batches(
        [_loader(tmp_path, dp_world_size=2, dp_rank=r) for r in range(2)], 5
    )
    saved = [_loader(tmp_path, dp_world_size=2, dp_rank=r) for r in range(2)]
    _global_batches(saved, 2)
    state = saved[0].state_dict()

    resumed = [
        _loader(
            tmp_path,
            dp_world_size=dp_world_size,
            dp_rank=r,
            num_tokens_per_batch=4 * 8 // dp_world_size,
        )
        for r in range(dp_world_size)
    ]
    for loader in resumed:
        loader.load_state_dict(state)
    for actual, expected in zip(_global_batches(resumed, 3), reference[2:]):
        torch.testing.assert_close(actual, expected)


def test_loader_warns_when_index_changed(tmp_path, caplog) -> None:
    saved = _loader(tmp_path)
    next(iter(saved))
    state = saved.state_dict()

    same = _loader(tmp_path)
    with caplog.at_level(logging.WARNING):
        same.load_state_dict(state)
    assert "sample index differs" not in caplog.text

    # A longer run indexes more samples, which reshuffles the order.
    longer = _loader(tmp_path, num_samples=200)
    with caplog.at_level(logging.WARNING):
        longer.load_state_dict(state)
    assert "sample index differs" in caplog.text
    assert longer.state_dict()["consumed_samples"] == 2


def test_loader_fingerprints_concatenated_dataset(tmp_path) -> None:
    other = str(tmp_path / "other")
    _write(other, _numbered_documents(num_documents=40, length=7))
    loader = _loader(tmp_path, data_paths=[str(tmp_path / "numbered"), other])
    assert isinstance(loader._dataset, ConcatenatedDataset)
    parts = json.loads(loader.state_dict()["index_fingerprint"])["index"].split(",")
    assert len(parts) == 2 and parts[0] != parts[1]


def test_loader_load_empty_state_is_noop(tmp_path) -> None:
    loader = _loader(tmp_path)
    expected = next(iter(_loader(tmp_path)))
    loader.load_state_dict({})
    torch.testing.assert_close(next(iter(loader))["input"], expected["input"])


@pytest.mark.parametrize(
    "state",
    [
        # The per-rank format before the global one.
        {"version": 1, "dp_world_size": 1, "dp_rank_0": {"consumed_samples": 0}},
        {"version": 3, "consumed_samples": 0, "index_fingerprint": ""},
    ],
)
def test_loader_load_state_dict_rejects_mismatch(tmp_path, state) -> None:
    loader = _loader(tmp_path)
    with pytest.raises(ValueError):
        loader.load_state_dict(state)


def test_loader_rejects_sequence_longer_than_context(tmp_path) -> None:
    with pytest.raises(ValueError, match="exceeds max_context_length"):
        _loader(tmp_path, sequence_length=16, num_tokens_per_batch=32)


def test_loader_rejects_too_few_max_documents(tmp_path) -> None:
    # 16 tokens / sequence_length 8 = 2 samples (documents) per batch.
    with pytest.raises(ValueError, match="max_num_documents"):
        _loader(tmp_path, max_num_documents=1)
    assert _loader(tmp_path, max_num_documents=2).max_num_documents == 2


def test_loader_rejects_fewer_samples_than_one_global_batch(tmp_path) -> None:
    with pytest.raises(ValueError, match="fewer than one global batch"):
        # 40 documents * 7 tokens / 8 ~ 34 samples < one global batch of 64.
        _loader(tmp_path, num_tokens_per_batch=8 * 64, max_context_length=8)


def test_loader_close_keeps_position(tmp_path) -> None:
    loader = _loader(tmp_path)
    iterator = iter(loader)
    next(iterator)
    next(iterator)
    loader.close()

    # close() drops the iterator but keeps consumed_samples, so iteration
    # resumes at the third batch.
    resumed = next(iter(loader))
    expected = list(_loader(tmp_path, repeat=False))[2]
    torch.testing.assert_close(resumed["input"], expected["input"])


# ------------------------------------------------ FIM
# ------------------------------------------------ FIM


class _CharTokenizer:
    """Maps characters to ``ord(c)``; FIM sentinels and EOS get small ids."""

    eos_id = 1
    _special = {"<fim_prefix>": 2, "<fim_middle>": 3, "<fim_suffix>": 4, "<fim_pad>": 5}

    def token_to_id(self, token: str) -> int | None:
        return self._special.get(token)

    def encode(self, text: str, *, add_bos: bool, add_eos: bool) -> list[int]:
        assert not add_bos and not add_eos
        return [ord(c) for c in text]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        assert not skip_special_tokens
        return "".join(chr(t) for t in token_ids)


def _build_fim(tmp_path, *, fim_rate: float, fim_spm_rate: float):
    prefix = str(tmp_path / "text")
    documents = [
        np.array([ord(c) for c in f"document number {i:03d}"] + [1]) for i in range(30)
    ]
    _write(prefix, documents)
    (dataset, _, _) = build(
        sizes=[20, 0, 0],
        sequence_length=40,
        blend=[prefix],
        split="100,0,0",
        path_to_cache=str(tmp_path / f"cache-{fim_rate}-{fim_spm_rate}"),
        tokenizer=_CharTokenizer(),
        node_uses_local_storage=False,
        random_seed=3,
        fim_rate=fim_rate,
        fim_spm_rate=fim_spm_rate,
    )
    return dataset


def test_fim_psm_layout(tmp_path) -> None:
    dataset = _build_fim(tmp_path, fim_rate=1.0, fim_spm_rate=0.0)
    sample = dataset[0]["text"]
    assert sample.shape == (41,)
    # Every document segment after an EOS starts with <fim_prefix> (PSM).
    eos_positions = np.flatnonzero(sample == 1)
    for position in eos_positions:
        if position + 1 < sample.shape[0]:
            assert sample[position + 1] == 2
    assert {2, 3, 4} <= set(sample.tolist())


def test_fim_spm_layout(tmp_path) -> None:
    dataset = _build_fim(tmp_path, fim_rate=1.0, fim_spm_rate=1.0)
    sample = dataset[0]["text"]
    # SPM starts each full segment with <fim_prefix>, <fim_suffix>.
    eos_positions = np.flatnonzero(sample == 1)
    for position in eos_positions:
        if position + 2 < sample.shape[0]:
            assert sample[position + 1] == 2 and sample[position + 2] == 4


def test_fim_rate_zero_leaves_samples_unchanged(tmp_path) -> None:
    dataset = _build_fim(tmp_path, fim_rate=0.0, fim_spm_rate=0.5)
    sample = dataset[0]["text"]
    assert not {2, 3, 4, 5} & set(sample.tolist())


# ------------------------------------------------ document masking and cost balancing


def _varied_documents(num_documents: int) -> list[np.ndarray]:
    """Like ``_numbered_documents`` but with lengths 1 to 23."""
    return [
        np.arange(1 + (d * 7) % 23, dtype=np.int64) + d * _DOC_STRIDE
        for d in range(num_documents)
    ]


def _pieces(text: np.ndarray) -> list[int]:
    """Lengths of the runs of consecutive tokens: the document pieces of a
    sample of numbered documents."""
    breaks = np.flatnonzero(text[1:] != text[:-1] + 1) + 1
    return np.diff(np.concatenate(([0], breaks, [len(text)]))).tolist()


def _build_varied(tmp_path, *, blend_of=None, sequence_length=16):
    prefixes = [str(tmp_path / "varied1"), str(tmp_path / "varied2")]
    for i, prefix in enumerate(prefixes):
        if not os.path.exists(get_idx_path(prefix)):
            _write(prefix, _varied_documents(60 + 20 * i))
    blend = [prefixes[0]] if blend_of is None else blend_of(*prefixes)
    return build(
        sizes=[40, 0, 0],
        sequence_length=sequence_length,
        blend=blend,
        split="100,0,0",
        path_to_cache=str(tmp_path / "cache"),
        tokenizer=None,
        node_uses_local_storage=False,
        random_seed=3,
    )[0]


@pytest.mark.parametrize(
    "blend_of",
    [None, lambda p1, p2: [p1, p2], lambda p1, p2: ["30", p1, "70", p2]],
    ids=["gpt", "concatenated", "blended"],
)
def test_document_lengths_match_sample_tokens(tmp_path, blend_of) -> None:
    dataset = _build_varied(tmp_path, blend_of=blend_of)
    for i in range(len(dataset)):
        text = dataset[i]["text"]
        lengths = dataset.document_lengths(i)
        assert lengths.sum() == len(text) == 17
        assert lengths.tolist() == _pieces(text)


def _varied_loader(tmp_path, **overrides) -> MegatronDataLoader:
    prefix = str(tmp_path / "varied1")
    if not os.path.exists(get_idx_path(prefix)):
        _write(prefix, _varied_documents(60))
    fields = dict(
        data_paths=[prefix],
        sequence_length=16,
        num_samples=48,
        split="100,0,0",
        data_cache_path=str(tmp_path / "cache"),
        num_workers=0,
        document_masking=True,
    )
    fields.update(overrides)
    dp_world_size = fields.pop("dp_world_size", 1)
    dp_rank = fields.pop("dp_rank", 0)
    return MegatronDataLoader.Config(**fields).build(
        dp_world_size=dp_world_size,
        dp_rank=dp_rank,
        tokenizer=None,
        max_context_length=16,
        num_tokens_per_batch=16,
    )


def test_loader_document_masking_restarts_positions(tmp_path) -> None:
    loader = _varied_loader(tmp_path)
    iterator = iter(loader)
    for _ in range(10):
        batch = next(iterator)
        tokens = batch["input"].numpy()
        positions = batch["positions"].numpy()
        starts = np.concatenate(([0], np.cumsum(_pieces(tokens))[:-1]))
        expected = np.arange(len(tokens)) - np.repeat(starts, _pieces(tokens))
        np.testing.assert_array_equal(positions, expected)
        # Pieces after the first start at their document's first token.
        np.testing.assert_array_equal(
            positions[starts[0] + _pieces(tokens)[0] :],
            tokens[starts[0] + _pieces(tokens)[0] :] % _DOC_STRIDE,
        )


def _all_micro_batches(sampler_of, num_replicas: int) -> list[list[list[int]]]:
    per_rank = [list(sampler_of(rank)) for rank in range(num_replicas)]
    return [list(step) for step in zip(*per_rank)]


def test_cost_balanced_sampler_keeps_each_windows_samples() -> None:
    def balanced(rank):
        return CostBalancedBatchSampler(
            total_samples=50,
            consumed_samples=0,
            micro_batch_size=2,
            num_replicas=3,
            rank=rank,
            window=4,
            cost=lambda i: float((i * 37) % 11),
            seed=0,
        )

    def plain(rank):
        return MegatronBatchSampler(
            total_samples=50,
            consumed_samples=0,
            micro_batch_size=2,
            num_replicas=3,
            rank=rank,
        )

    got, ref = _all_micro_batches(balanced, 3), _all_micro_batches(plain, 3)
    # 50 samples, global batch 6: 8 micro-batches in windows of 4 and 4.
    assert len(got) == len(ref) == 8
    for w in range(0, 8, 4):
        window = sorted(i for mb in got[w : w + 4] for r in mb for i in r)
        assert window == sorted(i for mb in ref[w : w + 4] for r in mb for i in r)
    assert all(len(r) == 2 for mb in got for r in mb)


def test_cost_balanced_sampler_evens_out_replicas() -> None:
    # Sample i costs 100 every 8th sample and 1 otherwise: in sample order every
    # micro-batch of 8 replicas has exactly one expensive sample.
    def cost(i):
        return 100.0 if i % 8 == 0 else 1.0

    def worst(sampler_of):
        total = 0.0
        for mb in _all_micro_batches(sampler_of, 8):
            total += max(sum(cost(i) for i in r) for r in mb)
        return total

    def balanced(rank):
        return CostBalancedBatchSampler(
            total_samples=64,
            consumed_samples=0,
            micro_batch_size=1,
            num_replicas=8,
            rank=rank,
            window=8,
            cost=cost,
            seed=0,
        )

    def plain(rank):
        return MegatronBatchSampler(
            total_samples=64,
            consumed_samples=0,
            micro_batch_size=1,
            num_replicas=8,
            rank=rank,
        )

    # Every micro-batch waits for its slowest replica: 8 x 100 in sample order,
    # 1 x 100 + 7 x 1 once the expensive samples share a micro-batch.
    assert worst(plain) == 800.0
    assert worst(balanced) == 107.0


def test_cost_balanced_sampler_evens_out_replicas_with_several_samples_each() -> None:
    # 4 samples per replica and micro-batch, 8 replicas: within a micro-batch of
    # 32 neighbors in cost, the greedy dealing (heaviest first, to the replica
    # with the lowest total) evens out each replica's sum.
    def cost(i):
        return float((i * 2654435761) % 1000 + 1)

    def balanced(rank):
        return CostBalancedBatchSampler(
            total_samples=512,
            consumed_samples=0,
            micro_batch_size=4,
            num_replicas=8,
            rank=rank,
            window=8,
            cost=cost,
            seed=0,
        )

    def imbalance(micro_batches):
        """Mean over micro-batches of the slowest replica's cost over the mean's."""
        ratios = []
        for mb in micro_batches:
            totals = [sum(cost(i) for i in replica) for replica in mb]
            ratios.append(max(totals) / (sum(totals) / len(totals)))
        return sum(ratios) / len(ratios)

    dealt = _all_micro_batches(balanced, 8)
    assert all(len(replica) == 4 for mb in dealt for replica in mb)
    # The same groups of 32, filled in order (4 consecutive samples per replica):
    # sorting alone leaves the heaviest 4 on replica 0.
    in_order = [
        [
            sorted(sum(mb, []), key=cost, reverse=True)[r * 4 : (r + 1) * 4]
            for r in range(8)
        ]
        for mb in dealt
    ]
    plain = [
        [list(range(g + r * 4, g + (r + 1) * 4)) for r in range(8)]
        for g in range(0, 512, 32)
    ]
    # Dealt: the slowest replica within 2% of the mean. Sorting alone, or plain
    # order, leaves it about 22% above the mean.
    assert imbalance(dealt) < 1.02
    assert imbalance(in_order) > 1.15 and imbalance(plain) > 1.15


def test_cost_balanced_sampler_resumes_mid_window() -> None:
    def sampler(consumed):
        return CostBalancedBatchSampler(
            total_samples=40,
            consumed_samples=consumed,
            micro_batch_size=1,
            num_replicas=2,
            rank=1,
            window=5,
            cost=lambda i: float((i * 13) % 7),
            seed=5,
        )

    full = list(sampler(0))
    assert list(sampler(6)) == full[3:]
    with pytest.raises(ValueError, match="whole number of global batches"):
        sampler(3)


def test_loader_balance_window_resumes_at_next_batch(tmp_path) -> None:
    loader = _varied_loader(tmp_path, balance_window=4, dp_world_size=2, dp_rank=1)
    iterator = iter(loader)
    for _ in range(5):
        next(iterator)
    state = loader.state_dict()
    expected = next(iterator)

    resumed = _varied_loader(tmp_path, balance_window=4, dp_world_size=2, dp_rank=1)
    resumed.load_state_dict(state)
    actual = next(iter(resumed))
    torch.testing.assert_close(actual["input"], expected["input"])
    torch.testing.assert_close(actual["positions"], expected["positions"])


def _served(samplers, num_micro_batches):
    """Sample indices served across all replicas, global micro-batch by micro-batch."""
    iterators = [iter(s) for s in samplers]
    return [i for _ in range(num_micro_batches) for it in iterators for i in next(it)]


@pytest.mark.parametrize(
    "before, after, consumed_micro_batches",
    [
        ((32, 4, 8), (32, 4, 16), 16),  # more replicas, mid-window
        ((32, 4, 8), (32, 4, 4), 13),  # fewer replicas
        ((32, 4, 8), (8, 4, 8), 20),  # smaller window
        ((32, 4, 8), (32, 2, 8), 7),  # smaller micro-batches
        ((32, 4, 8), (32, 4, 16), 32),  # at a window boundary
    ],
)
def test_cost_balanced_sampler_resume_with_new_setup_is_exact(
    before, after, consumed_micro_batches
) -> None:
    def samplers(consumed, setup, segments):
        window, mbs, replicas = setup
        return [
            CostBalancedBatchSampler(
                total_samples=100_000,
                consumed_samples=consumed,
                micro_batch_size=mbs,
                num_replicas=replicas,
                rank=r,
                window=window,
                cost=lambda i: float((i * 2654435761) % 1000),
                seed=7,
                segments=segments,
            )
            for r in range(replicas)
        ]

    first = samplers(0, before, None)
    served = _served(first, consumed_micro_batches)
    consumed = len(served)
    segments = samplers(consumed, before, None)[0].resume_segments(*after)
    window, mbs, replicas = after
    # Finish the carried-over samples, then one whole window of the new setup.
    n = len(segments[-1].first) // (mbs * replicas) + window
    served += _served(samplers(consumed, after, segments), n)
    # Exactly the samples an uninterrupted run would have finished by a window
    # boundary: none twice, none skipped.
    assert sorted(served) == list(range(len(served)))


def _cost_sampler(consumed, setup, segments=None, rank=0, cost=None):
    window, mbs, replicas = setup
    return CostBalancedBatchSampler(
        total_samples=100_000,
        consumed_samples=consumed,
        micro_batch_size=mbs,
        num_replicas=replicas,
        rank=rank,
        window=window,
        cost=cost or (lambda i: float((i * 2654435761) % 1000)),
        seed=7,
        segments=segments,
    )


@pytest.mark.parametrize(
    "before, after",
    [
        ((32, 4, 8), (32, 4, 16)),  # balanced, more replicas
        ((32, 4, 8), (0, 4, 8)),  # balancing turned off
        ((0, 4, 8), (32, 4, 16)),  # balancing turned on
        ((32, 4, 8), (32, 4, 8)),  # same setup, another cost (below)
    ],
)
def test_cost_balanced_sampler_resume_from_recorded_served_is_exact(
    before, after
) -> None:
    # The resumed run sorts by another cost: only the recorded served samples
    # tell which of the open window's samples are left.
    other_cost = lambda i: float((i * 40503) % 997)  # noqa: E731
    n = 19  # global micro-batches before the checkpoint
    replicas = before[2]
    served = _served([_cost_sampler(0, before, rank=r) for r in range(replicas)], n)
    consumed = len(served)
    at_save = _cost_sampler(consumed, before)
    recorded = at_save.served_in_open_window()
    segments = at_save.resume_segments(*after, served=recorded)[-1:]
    window, mbs, replicas = after
    left = len(segments[-1].first) // (mbs * replicas)
    resumed = [
        _cost_sampler(consumed, after, segments, rank=r, cost=other_cost)
        for r in range(replicas)
    ]
    served += _served(resumed, left + max(window, 1))
    assert sorted(served) == list(range(len(served)))


def test_loader_balance_resume_with_balancing_turned_off_is_exact(tmp_path) -> None:
    two = [
        _varied_loader(tmp_path, balance_window=4, dp_world_size=2, dp_rank=r)
        for r in range(2)
    ]
    served = _served([loader._batch_sampler() for loader in two], 3)
    two[0]._consumed_samples = len(served)
    state = two[0].state_dict()
    plain = [_varied_loader(tmp_path, dp_world_size=2, dp_rank=r) for r in range(2)]
    for loader in plain:
        loader.load_state_dict(state)
    # The 2 samples left of the interrupted window, then 3 in-order micro-batches.
    served += _served([loader._batch_sampler() for loader in plain], 1 + 3)
    assert sorted(served) == list(range(len(served)))


def test_loader_balance_resume_with_more_ranks_is_exact(tmp_path) -> None:
    # 2 ranks x 1 sample per micro-batch, window 4 (8 samples); stop after 3.
    two = [
        _varied_loader(tmp_path, balance_window=4, dp_world_size=2, dp_rank=r)
        for r in range(2)
    ]
    served = _served([loader._batch_sampler() for loader in two], 3)
    two[0]._consumed_samples = len(served)
    state = two[0].state_dict()
    four = [
        _varied_loader(tmp_path, balance_window=4, dp_world_size=4, dp_rank=r)
        for r in range(4)
    ]
    for loader in four:
        loader.load_state_dict(state)
    # The 2 samples left of the interrupted window plus 2 next ones, then a
    # whole window of 4 micro-batches x 4 ranks.
    served += _served([loader._batch_sampler() for loader in four], 1 + 4)
    assert sorted(served) == list(range(len(served)))


def test_loader_sample_cost_is_attention_of_document_pieces(tmp_path) -> None:
    loader = _varied_loader(tmp_path, balance_window=4)
    for idx in range(8):
        lengths = loader._dataset.document_lengths(idx)
        assert lengths.sum() == 17  # sequence_length + 1
        assert loader.sample_cost(idx) == float((lengths * lengths).sum())


def test_loader_document_masking_config_validation() -> None:
    base = dict(data_paths=["a"], sequence_length=8, num_samples=4)
    with pytest.raises(ValueError, match="needs document_masking"):
        MegatronDataLoader.Config(**base, balance_window=4)
    with pytest.raises(ValueError, match="FIM"):
        MegatronDataLoader.Config(**base, document_masking=True, fim_rate=0.5)
    with pytest.raises(ValueError, match="max_num_documents"):
        MegatronDataLoader.Config(**base, document_masking=True, max_num_documents=8)
    with pytest.raises(ValueError, match="balance_window"):
        MegatronDataLoader.Config(**base, document_masking=True, balance_window=-1)


# ------------------------------------------------ multi-rank


class TestMegatronDataLoaderDistributed(DTensorTestBase):
    """Two gloo ranks: global rank 0 builds and caches the indices, then a
    barrier, then rank 1 loads them (lm-engine's build-then-load order)."""

    @property
    def world_size(self):
        return 2

    @property
    def device_type(self):
        return "cpu"

    @with_comms
    def test_ranks_share_cache_and_split_global_batches(self):
        # Rank 0 picks a directory; everyone uses it.
        shared = [tempfile.mkdtemp() if self.rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        tmp_path = pathlib.Path(shared[0])
        if self.rank == 0:
            _write(str(tmp_path / "numbered"), _numbered_documents(40, 7))
        dist.barrier()

        loader = _loader(tmp_path, dp_world_size=2, dp_rank=self.rank)
        batch = next(iter(loader))

        cache_files = os.listdir(tmp_path / "cache")
        # One set of index files, written once by rank 0.
        assert (
            sum(name.endswith("-GPTDataset-shuffle_index.npy") for name in cache_files)
            == 1
        )
        # The global batch is samples [0, 4): rank r gets [2r, 2r + 2).
        expected = torch.cat(
            [
                torch.from_numpy(loader._dataset[i]["text"][:-1])
                for i in range(2 * self.rank, 2 * self.rank + 2)
            ]
        )
        torch.testing.assert_close(batch["input"], expected)

        gathered = [None, None]
        dist.all_gather_object(gathered, batch["input"])
        assert not torch.equal(gathered[0], gathered[1])

        loader.close()
        dist.barrier()
        if self.rank == 0:
            shutil.rmtree(tmp_path)

    @with_comms
    def test_dcp_balanced_resume_with_different_dp_degree_serves_every_sample_once(
        self,
    ):
        """A balanced run stopped mid-window at DP=2 and resumed through DCP at
        DP=1 serves the samples an uninterrupted run would: none twice, none
        skipped."""
        import torch.distributed.checkpoint as dcp

        shared = [tempfile.mkdtemp() if self.rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        tmp_path = pathlib.Path(shared[0])
        if self.rank == 0:
            _write(str(tmp_path / "numbered"), _numbered_documents(40, 7))
        dist.barrier()
        balanced = dict(document_masking=True, balance_window=2)

        def rows(batch):  # one tuple of input tokens per sample
            return [tuple(r) for r in batch["input"].view(-1, 8).tolist()]

        # DP=2, 2 samples per rank: a window is 2 global micro-batches of 4.
        saved = _loader(tmp_path, dp_world_size=2, dp_rank=self.rank, **balanced)
        mine = rows(next(iter(saved)))  # half the first window
        before = [None, None]
        dist.all_gather_object(before, mine)
        dcp.save({"dataloader": saved}, checkpoint_id=str(tmp_path / "ckpt"))

        # Both processes are now one DP rank each of a DP=1 run (e.g. TP=2).
        resumed = _loader(tmp_path, **balanced)
        dcp.load({"dataloader": resumed}, checkpoint_id=str(tmp_path / "ckpt"))
        iterator = iter(resumed)
        # The 4 samples left of the interrupted window (2 micro-batches of 2),
        # then a whole window of the new setup (2 micro-batches).
        after = [row for _ in range(4) for row in rows(next(iterator))]

        served = [row for part in before for row in part] + after
        expected = [tuple(resumed._dataset[i]["text"][:-1].tolist()) for i in range(12)]
        assert sorted(served) == sorted(expected)

        saved.close()
        resumed.close()
        dist.barrier()
        if self.rank == 0:
            shutil.rmtree(tmp_path)

    @with_comms
    def test_dcp_round_trip_with_different_dp_degree(self):
        """Every rank saves identical global keys; DCP keeps one copy and each
        rank of a run with another DP degree reads it back."""
        import torch.distributed.checkpoint as dcp

        shared = [tempfile.mkdtemp() if self.rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        tmp_path = pathlib.Path(shared[0])
        if self.rank == 0:
            _write(str(tmp_path / "numbered"), _numbered_documents(40, 7))
        dist.barrier()

        saved = _loader(tmp_path, dp_world_size=2, dp_rank=self.rank)
        iterator = iter(saved)
        for _ in range(3):
            next(iterator)
        dcp.save({"dataloader": saved}, checkpoint_id=str(tmp_path / "ckpt"))

        # Both processes are now one DP rank each of a DP=1 run (e.g. TP=2).
        resumed = _loader(tmp_path, num_tokens_per_batch=32)
        dcp.load({"dataloader": resumed}, checkpoint_id=str(tmp_path / "ckpt"))
        # Same data and position; the sampler record now names the DP=1 setup.
        index = lambda state: json.loads(state["index_fingerprint"])[
            "index"
        ]  # noqa: E731
        assert index(resumed.state_dict()) == index(saved.state_dict())
        assert resumed.state_dict()["consumed_samples"] == 12

        saved.close()
        resumed.close()
        dist.barrier()
        if self.rank == 0:
            shutil.rmtree(tmp_path)
