# Copyright (c) 2026, trainstation team

"""Rollouts of the six SWE sets to drop, from trainstation-project/qwen4-35b-a3b-miniswe-traces-tags.

    python swe_tag_drops.py <tags folder>/index.parquet <out folder>

Writes ``<source>.txt`` (one ``trial_name`` a line, for ``tokenize_traces.py --drop-ids``) with the rollouts that are
broken (a harness exception, or an exit status other than Submitted), whose task statement shares a 13-word span with
a SWE-bench Verified problem (``verified_13gram``: a leak against the eval) or whose text has chat-template control
strings (``marker``, ``marker_cmd``), and ``<source>-upstream.txt`` with those plus the rollouts that try to download
the task's own repository (``upstream_fetch``). Prints the counts per source and rule.
"""

import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    index, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    ix = pd.read_parquet(index)
    rules = {
        "broken": ix.exception.notna() | (ix.exit_status != "Submitted"),
        "verified_13gram": ix.verified_13gram.notna(),
        "marker": (ix.marker.fillna(0) > 0) | (ix.marker_cmd.fillna(0) > 0),
    }
    drop = rules["broken"] | rules["verified_13gram"] | rules["marker"]
    upstream = ix.upstream_fetch.fillna(0) > 0
    for source, g in ix.groupby("source"):
        (out / f"{source}.txt").write_text(
            "".join(f"{t}\n" for t in g.trial_name[drop[g.index]])
        )
        (out / f"{source}-upstream.txt").write_text(
            "".join(f"{t}\n" for t in g.trial_name[(drop | upstream)[g.index]])
        )
        counts = {
            k: int(v[g.index].sum())
            for k, v in {**rules, "upstream_fetch": upstream}.items()
        }
        print(
            f"{source}: {len(g)} rollouts; {counts}; drop {int(drop[g.index].sum())}, "
            f"with upstream_fetch {int((drop | upstream)[g.index].sum())}"
        )


if __name__ == "__main__":
    main()
