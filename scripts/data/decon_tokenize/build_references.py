# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build decon reference files from eval sets for ``decon detect``.

Each eval document is cut into ``--words-per-chunk``-word windows every
``--stride`` words (the last window is aligned to the document end; shorter
documents are skipped). Writes ``<output-dir>/references/<eval_key>/...`` for
``decon detect --evals-dir`` and ``<output-dir>/config.json``, outside
``references/`` so decon does not read it as an eval file.

``--eval-root`` holds one folder per eval dataset (``paloma``, ``proof-pile-2``),
each with the ``download-manifest.json`` written when it was downloaded; every
manifest entry must exist, so a missing shard fails instead of being omitted.

Example:
    python scripts/data/decon_tokenize/build_references.py \\
        --eval-root /data/openllm/raw --output-dir /data/openllm/decon-refs-200-100
"""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import zstandard

# Eval key -> dataset folder under --eval-root.
EVAL_DATASETS = {"open-web-math": "proof-pile-2", "paloma": "paloma"}


def chunk_starts(num_words: int, words_per_chunk: int, stride: int) -> list[int]:
    """Window starts covering a document; the tail gets a full-size window."""
    last_start = num_words - words_per_chunk
    starts = list(range(0, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Must not exist yet"
    )
    parser.add_argument("--words-per-chunk", type=int, default=200)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument(
        "--eval-sets",
        nargs="+",
        choices=list(EVAL_DATASETS),
        default=list(EVAL_DATASETS),
    )
    args = parser.parse_args()
    if not 0 < args.stride <= args.words_per_chunk:
        parser.error("--stride must be in (0, --words-per-chunk]")
    eval_sets = [key for key in EVAL_DATASETS if key in args.eval_sets]

    config = {
        "words_per_chunk": args.words_per_chunk,
        "stride": args.stride,
        "eval_sets": eval_sets,
    }
    # A new directory prevents reruns from mixing old and new references.
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Reference config: {json.dumps(config)}", flush=True)

    doc_id = 0
    # Decon dedupes matches on (eval_key, eval_instance_index, ...), so the index
    # must be unique within an eval key across splits.
    indices = Counter()
    for eval_key in eval_sets:
        dataset_dir = args.eval_root / EVAL_DATASETS[eval_key]
        manifest = json.loads((dataset_dir / "download-manifest.json").read_text())
        skipped_short = 0
        for entry in sorted(manifest["files"], key=lambda entry: entry["path"]):
            relative_path = Path(entry["path"])
            source_path = dataset_dir / relative_path
            reference_path = (
                args.output_dir / "references" / eval_key / relative_path.with_suffix("")
            )
            reference_path.parent.mkdir(parents=True, exist_ok=True)
            opener = gzip.open if source_path.suffix == ".gz" else zstandard.open
            with opener(source_path, "rt", encoding="utf-8") as source, open(
                reference_path, "w", encoding="utf-8"
            ) as destination:
                for line_index, line in enumerate(source):
                    text = json.loads(line)["text"]
                    if not isinstance(text, str):
                        raise ValueError(
                            f"Non-string text in {source_path}:{line_index + 1}"
                        )
                    words = text.split()
                    if len(words) < args.words_per_chunk:
                        skipped_short += 1
                        continue
                    starts = chunk_starts(
                        len(words), args.words_per_chunk, args.stride
                    )
                    for chunk_index, start in enumerate(starts):
                        end = start + args.words_per_chunk
                        chunk = " ".join(words[start:end])
                        # Decon calls the reference text 'question'.
                        record = {
                            "question": chunk,
                            "doc_id": doc_id,
                            "eval_key": eval_key,
                            "split": relative_path.parts[1],
                            "eval_instance_index": indices[eval_key],
                            "fingerprint": hashlib.sha256(
                                chunk.encode("utf-8")
                            ).hexdigest()[:16],
                            "source_file": str(relative_path),
                            "source_line": line_index,
                            "chunk_index": chunk_index,
                            "word_start": start,
                            "word_end": end,
                        }
                        destination.write(json.dumps(record, ensure_ascii=False) + "\n")
                        doc_id += 1
                        indices[eval_key] += 1
        print(
            f"Prepared {indices[eval_key]} {eval_key} reference chunks; skipped "
            f"{skipped_short} documents shorter than {args.words_per_chunk} words",
            flush=True,
        )

    print(f"Prepared {doc_id} total reference chunks", flush=True)
    if doc_id == 0:
        raise ValueError(
            f"No eval document has a full {args.words_per_chunk}-word reference block"
        )


if __name__ == "__main__":
    main()
