"""Build four-panel GRPO charts from saved rollouts and paired AIME samples.

From the project root use python rl/analysis/plot_grpo_curves.py 8 9 10
Requires matplotlib and numpy. No model or training code is loaded.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import argparse
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent / "grpo" / "runs"
NAMES = {8: "sync-grpo-32k", 9: "async-grpo-64k", 10: "mix11b-async-grpo-64k"}
CAPS = ("pass@1", "pass@1_cap64k", "pass@1_cap32k")


def read(path):
    return json.loads(path.read_text())


def evaluation(folder):
    def key(row):
        return row["problem_id"], row["sample_idx"]

    results = {}
    for year in ("aime25", "aime26"):
        path = folder / year
        meta = read(path / "summary.json")
        if not meta["complete"] or meta["num_scored"] != 150 or meta["request_error_frac"]:
            raise ValueError(f"Incomplete evaluation in {path}")
        with (path / "scores.jsonl").open() as f:
            scores = {key(row): int(row["passed"]) for row in map(json.loads, f)}
        if len(scores) != 150 or set(Counter(k[0] for k in scores).values()) != {5}:
            raise ValueError(f"Expected 30 problems and 5 draws per problem in {path}")
        counts = Counter(dict.fromkeys((*CAPS, "truncated_frac", "mean_completion_tokens"), 0))
        with (path / "samples.jsonl").open() as f:
            for row in map(json.loads, f):
                passed = scores.pop(key(row))
                n = row["completion_tokens"]
                counts["pass@1"] += passed
                counts["pass@1_cap64k"] += passed * (n <= 65536)
                counts["pass@1_cap32k"] += passed * (n <= 32768)
                counts["mean_completion_tokens"] += n
                counts["truncated_frac"] += row["finish_reason"] == "length"
        if scores or not 0 <= counts[CAPS[2]] <= counts[CAPS[1]] <= counts[CAPS[0]]:
            raise ValueError(f"Invalid sample/score pairing in {path}")
        wb = read(folder / "wandb_metrics.json")
        for k in ("pass@1", "pass@1_cap32k"):
            if year + "/" + k in wb and counts[k] != round(wb[year + "/" + k] * 1.5):
                raise ValueError(f"Different {k} in {path}")
        results.update({year + "/" + k: n / 150 for k, n in counts.items()})
    for k in counts:
        results["aime/" + k] = (results["aime25/" + k] + results["aime26/" + k]) / 2
    return results


def collect(run):
    folder, = RUNS.glob(f"*-RL{run}-*")
    rows = {}
    name = "train_metrics.json" if run == 8 else "metrics.json"
    for path in (folder / "rollouts").glob("step-*/" + name):
        i = int(path.parent.name.split("-")[-1])
        if run == 8 and not (path.parent / "TRAIN_DONE").exists():
            continue
        data = read(path)
        m = data.get("metrics", data)
        if m["rl_step"] != i + int(run == 10):
            raise ValueError(f"Unexpected step convention for {path}")
        rows[i] = {"policy_step": i, "update": i + 1,
                   "rollout/reward_mean": m["rollout/reward_mean"],
                   "rollout/share_truncated": m["rollout/share_truncated"]}
    if sorted(rows) != list(range(len(rows))):
        raise ValueError("Training records have gaps")
    for path in sorted((folder / "eval").glob("step-*/wandb_metrics.json")):
        i = int(path.parent.name.split("-")[-1])
        if read(path)["train_step"] != i:
            raise ValueError(f"Unexpected eval policy step for {path}")
        rows.setdefault(i, {"policy_step": i}).update(evaluation(path.parent))
    return [rows[i] for i in sorted(rows)]


def export(run):
    rows = collect(run)
    if not rows:
        print(NAMES[run], "No training or AIME records yet")
        return
    name = OUT / NAMES[run]
    with name.with_suffix(".csv").open("w") as f:
        c = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        c.writeheader()
        c.writerows(rows)
    train = [r for r in rows if "update" in r]
    ev = [r for r in rows if "aime/pass@1" in r]
    print(name.name, len(train), "updates, step and pass@1 at 131K, 64K, 32K")
    for r in ev:
        print(r["policy_step"], *[round(100*r["aime/" + k], 2) for k in CAPS])
    if train and ev:
        plot(run, name, train, ev)

def plot(run, name, train, ev):
    navy, sub = "#122941", "#485e72"
    blue, teal, amber, violet = "#1267ba", "#00867b", "#c85218", "#7553b0"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.left": False, "axes.spines.right": False, "axes.edgecolor": "#ccd9e1",
                         "xtick.color": sub, "ytick.color": sub, "text.color": navy,
                         "xtick.major.size": 0, "ytick.major.size": 0})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    fig.subplots_adjust(top=.82, bottom=.147, left=.073, right=.969, wspace=.19, hspace=.51)
    title = "Synchronous GRPO at 32K" if run == 8 else "Asynchronous GRPO + TIS at 64K"
    start = "MB3 start   ·   GURU" if run != 10 else "11.1B-token SFT   ·   Math mix"
    last = ev[-1]["policy_step"]
    xmax = max(10, len(train)-1, last)
    gap = 10 if xmax <= 70 else 20 if xmax <= 160 else 50
    fig.text(.041, .949, title, fontsize=23, weight="bold")
    fig.text(.042, .902, f"Granite 4.1 3B   ·   {start}   ·   16 prompts × 16 samples   ·   "
             f"{len(train)} updates   ·   Last AIME evaluation at step {last}", color=sub, fontsize=12)

    def panel(idx, title, low, high, step=10, unit="%", right=.04):
        a = axes.flat[idx]
        a.set_title(title, loc="left", pad=11, fontsize=13.4, weight="bold")
        a.grid(axis="y", color="#e4eaef", linewidth=.85)
        a.set_axisbelow(True)
        a.set_xticks(range(0, xmax+1, gap))
        a.set_xlim(-xmax*.016, xmax*(1+right))
        a.tick_params(pad=6, labelsize=10.5)
        a.set_yticks(np.arange(math.ceil(low/step)*step, high+.01, step))
        a.set_ylim(low, high)
        a.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.0f}{unit}"))
        return a

    for ix, title, k, color in [
            (0, "Training reward  ·  all rollouts", "rollout/reward_mean", blue),
            (1, "Truncated rollouts", "rollout/share_truncated", amber)]:
        v = np.asarray([r[k] for r in train])*100
        lo = math.floor((min(v)-1)/5)*5
        hi = math.ceil((max(v)+1)/5)*5
        a = panel(ix, title, lo, max(lo+20, hi), 5 if hi-lo <= 35 else 10)
        a.plot(v, color=color, alpha=.25, lw=1.2)
        w = min(5, len(v))
        avg = np.convolve(v, np.ones(w)/w, mode="valid")
        a.plot(np.arange(w-1, len(v)), avg, lw=2.35, color=color)
        a.scatter([len(v)-1], [avg[-1]], s=26, color=color, zorder=4)

    x = [row["policy_step"] for row in ev]
    scores = np.asarray([[100*r["aime/"+k] for r in ev] for k in CAPS])
    low = min(39, scores.min()-5)
    high = max(70, scores.max()+5)
    a = panel(2, "AIME 2025 + 2026  ·  pass@1", low, high, 5, right=.22)
    colors = [blue, amber, teal]
    labels = ["131K", "64K*", "32K*"]
    ends = scores[:, -1].copy()
    margin = (high-low) * .115
    ends[0] = max(ends[0], ends[1]+margin)
    ends[2] = min(ends[2], ends[1]-margin)
    for j, (v, color, lab, y) in enumerate(zip(scores, colors, labels, ends)):
        a.plot(x, v, color=color, marker="o", markersize=6, markeredgecolor="white", lw=2.15)
        a.plot([last+.005*xmax, last+.045*xmax], [v[-1], y], color=color, lw=1.1, alpha=.65)
        a.text(last+.055*xmax, y, f"{lab}  {v[-1]:.1f}%", color=color,
               va="center", weight="bold", fontsize=10.3)
        for step, val in zip(x[:-1], v[:-1]):
            if step % gap or (step > last - gap*.8 and step != 0):
                continue
            if j == 1 and (val-scores[2, x.index(step)] < 5):
                continue
            a.annotate(f"{val:.1f}%", (step, val), xytext=(10 if not step else 0, 8 if j==0 else -15),
                       textcoords="offset points", ha="center", fontsize=9.4, color=color, weight="bold")

    lengths = [row["aime/mean_completion_tokens"]/1000 for row in ev]
    a = panel(3, "AIME  ·  mean completion length", min(27, min(lengths)-4),
              max(59, max(lengths)+5), 5, "k")
    a.plot(x, lengths, color=violet, marker="o", markersize=6, markeredgecolor="white", lw=2.2)
    for step, val in zip(x, lengths):
        if step != last and step % gap:
            continue
        a.annotate(f"{val:.1f}k", (step, val), xytext=(11 if not step else 0, 9),
                   textcoords="offset points", ha="center", fontsize=10, color=violet, weight="bold")
    for a in axes[1]:
        a.set_xlabel("Policy step", color=sub, labelpad=5)
    fig.text(.042, .053, "Training shows raw values (faint) and trailing 5-step means. Policy step 0 generated update 1. "
             "Each evaluation uses 60 problems × 5 samples.", color=sub, fontsize=10.8)
    fig.text(.042, .025, "* 32K and 64K are retrospective caps on the same 131K samples. "
             "Completions over 32,768 or 65,536 tokens count as incorrect at that cap.", color=sub, fontsize=10.8)
    fig.savefig(name.with_suffix(".png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, nargs="+", choices=list(NAMES))
    for run in parser.parse_args().runs:
        export(run)

