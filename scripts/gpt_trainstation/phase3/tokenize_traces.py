# Copyright (c) 2026, trainstation team

"""Tokenize agentic traces (one rollout per JSONL or parquet row) for Phase 3.2.

    python tokenize_traces.py --tokenizer <kimi-k3-d1-qwen4 folder> --tools <tools.json> --out <folder> \\
        <traces/*.jsonl.gz ...>

This is scripts/data/prepare_qwen4_sft.py (same rendering, same split by task prompt, same output) with a row
filter for the trainstation-project mini-swe-agent trace sets. ``--outcomes all`` (default) keeps every rollout,
solved or not. ``--outcomes solved`` keeps ``reward == 1.0`` and, where the row has one, ``oracle_reward == 1.0``
(the task's gold patch passes its verifier). Rows longer than ``--max-tokens`` are dropped either way.
``--drop-verifier-access`` also drops rollouts whose commands read or search for the verifier's files
(``verifier_access.py``). Phase 3 (data_prep_1223) also passes:

- ``--min-assistant-turns 2``: drops rollouts with fewer assistant turns (crashed or one-shot starts).
- ``--drop-identity``: drops rollouts whose assistant text matches ``IDENTITY``: it says it is Qwen or works as
  Qwen or Claude Code (first person, so a task that only mentions a Qwen system prompt stays), or it recites the
  serving stack's hidden instruction about the "assistant identity".
- ``--drop-ids <file>``: drops the rollouts whose ``trial_name`` or ``trajectory_id`` is a line of the file (the
  tag-based drops of data_prep_1223/swe_tag_drops.py).
- ``--mask-rejected-turns`` (the terminal sets; ``mask`` in sets.tsv): keeps the assistant turns the harness rejected (the next user or tool message starts
  with one of ``REJECTED``; none of their tool calls ran) in the context but takes them out of the loss, as the
  trainstation-project trace cards ask. Each assistant turn is one run of ones in ``loss_mask``; a row where the
  runs and the turns do not match raises. A rollout whose every assistant turn was rejected is dropped.
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import multiprocessing
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data"))
import prepare_qwen4_sft as prep  # noqa: E402
from verifier_access import verifier_access  # noqa: E402

IDENTITY = re.compile(
    r"\b(?:I am|I'm)\s+(?:the\s+)?(?:Qwen|Tongyi)\b|\bmy name is Qwen\b"
    r"|\bQwen, an AI assistant (?:trained|created|developed) by Alibaba"
    r"|\b(?:function|act)(?:s|ing)?\s+as\s+(?:Qwen|Tongyi|Claude Code)\b|\bAs Claude Code, I\b"
    r"|(?i:\bassistant(?:'s)?\s+identity\b)"
)
REJECTED = (
    "Your previous response reached the output token limit",
    "Tool call error:",
    "Not executed:",
)


def _text(value) -> str:
    return (
        value if isinstance(value, str) else "" if value is None else json.dumps(value)
    )


def rejected_turns(messages: list[dict]) -> list[int]:
    """Indices (among the assistant turns) of the turns the harness rejected."""
    turns, rejected = [
        i for i, m in enumerate(messages) if m.get("role") == "assistant"
    ], []
    for k, i in enumerate(turns):
        end = turns[k + 1] if k + 1 < len(turns) else len(messages)
        if any(
            messages[j].get("role") in ("user", "tool")
            and _text(messages[j].get("content")).lstrip().startswith(REJECTED)
            for j in range(i + 1, end)
        ):
            rejected.append(k)
    return rejected


def mask_turns(loss_mask: list[int], turns: list[int], num_turns: int) -> list[int]:
    """``loss_mask`` with the runs of ones of the given assistant turns set to zero."""
    runs = [
        i
        for i in range(len(loss_mask))
        if loss_mask[i] and (i == 0 or not loss_mask[i - 1])
    ]
    if len(runs) != num_turns:
        raise ValueError(f"{len(runs)} loss runs for {num_turns} assistant turns")
    mask = list(loss_mask)
    for k in turns:
        i = runs[k]
        while i < len(mask) and mask[i]:
            mask[i] = 0
            i += 1
    return mask


def has_identity_claim(messages: list[dict]) -> bool:
    return any(
        m.get("role") == "assistant"
        and IDENTITY.search(
            _text(m.get("content")) + "\n" + _text(m.get("reasoning_content"))
        )
        for m in messages
    )


def select(
    records,
    counts,
    outcomes,
    drop_verifier_access=False,
    min_assistant_turns=1,
    drop_identity=False,
    drop_ids=frozenset(),
):
    for r in records:
        if drop_ids and (r.get("trial_name") or r.get("trajectory_id")) in drop_ids:
            counts["skipped: --drop-ids"] += 1
            continue
        if min_assistant_turns > 1 or drop_identity:
            messages = prep._to_conversation(r)[0]
            if (
                sum(m.get("role") == "assistant" for m in messages)
                < min_assistant_turns
            ):
                counts[
                    f"skipped: fewer than {min_assistant_turns} assistant turns"
                ] += 1
                continue
            if drop_identity and has_identity_claim(messages):
                counts["skipped: identity"] += 1
                continue
        if drop_verifier_access:
            hit = verifier_access(prep._to_conversation(r)[0])
            if hit:
                counts[f"skipped: verifier access ({hit})"] += 1
                continue
        r.pop(
            "tools", None
        )  # --tools is used for every row (some sets store the row's tools in another layout)
        if outcomes == "all":
            counts["solved" if r.get("reward") == 1.0 else "not solved"] += 1
            yield r
        elif r.get("reward") != 1.0:
            counts["skipped: not resolved"] += 1
        elif r.get("oracle_reward", 1.0) != 1.0:
            counts["skipped: the task failed its oracle check"] += 1
        else:
            yield r


def tokenize_file(args, path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    drop_ids = (
        frozenset(Path(args.drop_ids).read_text().split())
        if args.drop_ids
        else frozenset()
    )
    return tokenize_records(prep._read_records(path), tokenizer, args, drop_ids)


def tokenize_records(records, tokenizer, args, drop_ids=frozenset()):
    counts = collections.Counter()
    kept = select(
        records,
        counts,
        args.outcomes,
        drop_verifier_access=args.drop_verifier_access,
        min_assistant_turns=args.min_assistant_turns,
        drop_identity=args.drop_identity,
        drop_ids=drop_ids,
    )
    kwargs = dict(
        max_tokens=args.max_tokens,
        tools=json.loads(Path(args.tools).read_text()) if args.tools else None,
        reasoning_effort=args.reasoning_effort,
    )
    if not args.mask_rejected_turns:
        rows, row_counts = prep.tokenize_rows(kept, tokenizer, **kwargs)
        return rows, counts + row_counts
    rows = []
    for r in kept:
        row, row_counts = prep.tokenize_rows([r], tokenizer, **kwargs)
        counts += row_counts
        if not row:
            continue
        messages = prep._to_conversation(r)[0]
        turns = rejected_turns(messages)
        input_ids, loss_mask = row[0]
        if turns:
            mask = mask_turns(
                loss_mask, turns, sum(m.get("role") == "assistant" for m in messages)
            )
            # Nothing to train on, and write_splits needs a loss token.
            if not any(mask):
                counts["skipped: every assistant turn rejected"] += 1
                continue
            counts["rejected turns masked"] += len(turns)
            counts["loss tokens masked"] += sum(loss_mask) - sum(mask)
            loss_mask = mask
        rows.append((input_ids, loss_mask))
    return rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tools", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--outcomes", choices=("all", "solved"), default="all")
    parser.add_argument("--max-tokens", type=int, default=131072)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--eval-fraction", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=64)
    parser.add_argument(
        "--drop-verifier-access",
        action="store_true",
        help="drop rollouts whose commands read or search for the verifier's files (verifier_access.py)",
    )
    parser.add_argument("--min-assistant-turns", type=int, default=1)
    parser.add_argument("--drop-identity", action="store_true")
    parser.add_argument(
        "--drop-ids", help="file of trial_name / trajectory_id values to drop"
    )
    parser.add_argument("--mask-rejected-turns", action="store_true")
    args = parser.parse_args()

    rows, counts = [], collections.Counter()
    with multiprocessing.Pool(args.num_workers) as pool:
        for path_rows, path_counts in pool.imap(
            functools.partial(tokenize_file, args), args.inputs
        ):
            rows += path_rows
            counts += path_counts
    sizes = prep.write_splits(rows, args.out, eval_fraction=args.eval_fraction)
    lengths = [len(r[0]) for r in rows]
    print(dict(counts))
    print(
        f"train {sizes['train']} rows, eval {sizes['eval']} rows; tokens {sum(lengths)}, "
        f"supervised {sum(sum(r[1]) for r in rows)}, max length {max(lengths, default=0)}"
    )


if __name__ == "__main__":
    main()
