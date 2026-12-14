# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Progress and finish estimate of each run from its trainer log. usage: eta.py <logs dir> <run>:<total steps> ..."""
import datetime as dt, re, sys

ansi = re.compile(r"\x1b\[[0-9;]*m")
for spec in sys.argv[2:]:
    run, total = spec.split(":")
    total = int(total)
    pts = []
    try:
        for l in open(f"{sys.argv[1]}/{run}.log", errors="replace"):
            m = re.search(
                r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ .* step: +(\d+) +loss",
                ansi.sub("", l),
            )
            if m and "validate" not in l:
                pts.append((dt.datetime.fromisoformat(m[1]), int(m[2])))
    except FileNotFoundError:
        print(run, "no log")
        continue
    if len(pts) < 3:
        print(run, "no steps yet")
        continue
    t1, s1 = pts[-1]
    back = [
        p
        for p in pts
        if p[1] <= s1 - min(300, (s1 - pts[0][1]) // 2)
        and p[0] > t1 - dt.timedelta(hours=1)
    ] or pts[:1]
    t0, s0 = back[-1]
    rate = (t1 - t0).total_seconds() / max(s1 - s0, 1)
    print(
        f"{run}: step {s1}/{total} at {t1:%H:%M:%S}, {rate:.2f} s/step over the last {s1-s0} steps, training ends about {t1 + dt.timedelta(seconds=rate*(total-s1)):%m-%d %H:%M} UTC"
    )
