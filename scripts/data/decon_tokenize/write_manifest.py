# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Write the provenance manifest of one decontaminated, tokenized group.

Run by ``decon_tokenize.sbatch`` after merging; records the input shards,
decon settings and removals, tokenizer identity, and the output dataset's
document/token counts and sha256s.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.data.megatron_preprocess import load_tokenizer
from torchtitan.components.data.megatron import MMapIndexedDataset
from torchtitan.components.data.megatron.bin import get_bin_path
from torchtitan.components.data.megatron.indexed_dataset import get_idx_path


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", type=Path, required=True, help="Plan line (JSON)")
    parser.add_argument("--dataset-prefix", required=True, help="Merged dataset")
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--references", required=True, help="Where they came from")
    parser.add_argument("--references-config", type=Path, required=True)
    parser.add_argument("--threshold", required=True)
    parser.add_argument("--decon-version", required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-source", required=True, help="repo@commit")
    parser.add_argument("--tokenizer-class", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # decon writes one report per contaminated shard (its training_file field is
    # only the file name) and one line per match; a document can match several
    # eval chunks.
    matches = [
        (report, json.loads(line)["training_line"])
        for report in sorted(args.reports_dir.rglob("*.jsonl"))
        for line in report.open()
    ]
    removed = set(matches)

    index = MMapIndexedDataset(args.dataset_prefix).index
    tokenizer = load_tokenizer(str(args.tokenizer_dir), args.tokenizer_class)
    outputs = {}
    for path in map(
        Path, (get_bin_path(args.dataset_prefix), get_idx_path(args.dataset_prefix))
    ):
        outputs[path.name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}

    manifest = {
        "group": json.loads(args.group.read_text()),
        "decon": {
            "version": args.decon_version,
            "contamination_score_threshold": args.threshold,
            "purify": True,
            "references": args.references,
            "reference_config": json.loads(args.references_config.read_text()),
            "num_contaminated_matches": len(matches),
            "num_removed_docs": len(removed),
        },
        "tokenizer": {
            "source": args.tokenizer_source,
            "class": args.tokenizer_class,
            "files_sha256": {
                path.name: file_sha256(path)
                for path in sorted(args.tokenizer_dir.iterdir())
                if path.is_file()
            },
            "eos_id": tokenizer.eos_id,
            "vocab_size": tokenizer.get_vocab_size(),
        },
        "dataset": {
            "dtype": np.dtype(index.dtype).name,
            "num_docs": len(index.document_indices) - 1,
            "num_tokens": int(index.sequence_lengths.sum(dtype=np.int64)),
            "files": outputs,
        },
    }
    args.output.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
