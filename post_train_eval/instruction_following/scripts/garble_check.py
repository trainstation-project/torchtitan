# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Garble gate: the share of corrupted samples in a run's generations.jsonl.

With vLLM prefix caching on, long-running servers corrupted 9-26% of samples after about 400 IFEval prompts (word
salad from the first token, stray </think> or <|...|> tokens, reasoning text in thinking-off answers). A sample is
corrupted if
  * thinking off: its answer has >= 3 word-salad signatures in its first 1,500 characters or has </think> or <| in
    its first 20 characters, or the sample has any reasoning text;
  * thinking on: its reasoning or its answer fails the same signature and token checks.
An attempt passes at <= 0.5% corrupted samples. A failing attempt is regenerated on a fresh server, and the new
attempt is also accepted if its rate repeats the previous one (|delta| <= max(0.5, 0.5 x previous)); this is the
rule our checkpoint runs were gated with. Rates are compared after rounding to one decimal, as printed, so the pass
limit is effectively < 0.55%.

    python scripts/garble_check.py RUN_DIR [--prev-pct P]    # exit 0 = accepted, 1 = rerun on a fresh server
"""

import argparse
import json
import re
import sys
from pathlib import Path

SIG = re.compile(
    r"(?:'s){2,}|,'s|\bhave have\b|\balso also\b|had\.,|\.,'s|'s\.,|\bcan have have\b|\bdon't\."
)
GATE_PCT = 0.5


def _salad(text: str) -> bool:
    return (
        len(SIG.findall(text[:1500])) >= 3
        or "</think>" in text[:20]
        or "<|" in text[:20]
    )


def broken(sample: dict, *, thinking: bool) -> bool:
    if not thinking:
        return _salad(sample["content"] or "") or bool(sample["reasoning"])
    return any(
        _salad(t) for t in (sample.get("reasoning") or "", sample.get("content") or "")
    )


def verdict(pct: float, prev_pct: float | None) -> str:
    if pct <= GATE_PCT:
        return "PASS"
    if prev_pct is not None and abs(pct - prev_pct) <= max(0.5, 0.5 * prev_pct):
        return f"ACCEPTED, rate repeats on a fresh server ({prev_pct}% -> {pct}%)"
    return "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument(
        "--prev-pct",
        type=float,
        default=None,
        help="corrupted percent of the previous attempt on another server",
    )
    args = ap.parse_args()
    meta = json.loads((args.run_dir / "meta.json").read_text())
    # meta.json files from older pte revisions may record mode: base (raw completion, never thinking).
    thinking = (
        meta.get("mode") != "base"
        and meta["model"].get("chat_template_kwargs", {}).get("enable_thinking")
        is not False
    )
    rows = [
        json.loads(line)
        for line in (args.run_dir / "generations.jsonl").read_text().splitlines()
        if line.strip()
    ]
    num_samples = sum(len(r["samples"]) for r in rows)
    num_bad = sum(broken(s, thinking=thinking) for r in rows for s in r["samples"])
    bad_items = [
        i
        for i, r in enumerate(rows)
        if any(broken(s, thinking=thinking) for s in r["samples"])
    ]
    pct = float(f"{100 * num_bad / num_samples:.1f}")
    result = verdict(pct, args.prev_pct)
    print(
        f"{args.run_dir}: thinking={thinking} items {len(rows)} corrupted samples {num_bad}/{num_samples} = {pct:.1f}% "
        f"(gate {GATE_PCT}%); items with any: {len(bad_items)}, first positions {bad_items[:15]}: {result}"
    )
    return 1 if result == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
