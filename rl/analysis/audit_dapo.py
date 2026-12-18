"""Offline DAPO length-budget checks for the 3B Granite math screen.

Run with python rl/analysis/audit_dapo.py. Reads fixed local records only.
A shorter budget is a retrospective cutoff, not a new rollout or training run.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
from statistics import mean

ROOT = Path(__file__).resolve().parent
SCREEN = ROOT / "filters" / "mix11b-19bad46b-seed42-x4-mixed2000"


def length_penalty(n, limit, buffer):
    """Eq. 13, with the original reward scale of +/-1."""
    if not 0 < buffer <= limit or n < 0:
        raise ValueError("invalid length settings")
    return -min(1.0, max(0.0, (n - limit + buffer) / buffer))


def screen_records():
    done = json.loads((SCREEN / "DONE.json").read_text())
    for name, key in [("outcomes", "outcomes_sha256"), ("selected", "sha256")]:
        data = (SCREEN / (name + ".jsonl")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == done[key]
    rows = [json.loads(line) for line in (SCREEN / "outcomes.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["index"] < done["prefix"]]
    selected = [json.loads(line)["id"] for line in (SCREEN / "selected.jsonl").read_text().splitlines()]
    assert [r["index"] for r in rows] == list(range(done["prefix"]))
    assert [r["problem_id"] for r in rows if 0 < sum(r["rewards"]) < 4] == selected
    assert all(len(r["lengths"]) == len(r["finish"]) == len(r["rewards"]) == 4 for r in rows)
    prompt = {}
    for path in SCREEN.glob("attempts-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            p = prompt.setdefault(row["problem_id"], row["prompt_tokens"])
            assert p == row["prompt_tokens"]
    return rows, set(selected), prompt


def count(rows, prompt, budget, buffer):
    """Use a fixed response limit, or the true 64K context minus each prompt."""
    c = Counter()
    for r in rows:
        m = 65536 - prompt[r["problem_id"]]
        limit = m if budget is None else budget
        assert limit <= m
        correct = wrong = 0
        for n, f, reward in zip(r["lengths"], r["finish"], r["rewards"], strict=True):
            assert f == "stop" or (f == "length" and n == m and reward == 0)
            cut = n > limit or f == "length"
            length = min(n, limit)
            right = int(not cut and reward == 1)
            correct += right
            wrong += int(not cut and reward == 0)
            c["answers"] += 1
            c["observed_correct"] += reward
            c["correct"] += right
            c["cut"] += cut
            c["tokens"] += length
            c["cut_tokens"] += length * cut
            c["penalized_finished"] += (not cut and length_penalty(length, limit, buffer) < 0)
            c["penalized_correct"] += right and length_penalty(length, limit, buffer) < 0
        c["questions"] += 1
        c["mixed"] += 0 < correct < 4
        c["contrast"] += correct > 0 and wrong > 0
    return dict(c)


def training_replay():
    """Replay saved, admitted G=16 groups. All samples use their recorded lengths."""
    run, = (ROOT.parent / "grpo/runs").glob("*-RL9-*")
    totals = Counter()
    ratios = []
    for i in range(100):
        folder = run / "rollouts" / f"step-{i}"
        ids = set(json.loads((folder / "batch.json").read_text())["draws"])
        m = json.loads((folder / "metrics.json").read_text())
        assert m["check/first_update_max_abs_log_ratio"] == 0
        c = Counter()
        for line in (folder / "groups_all.jsonl").read_text().splitlines():
            g = json.loads(line)
            if g["draw"] not in ids:
                continue
            assert len(g["rewards"]) == 16 and 0 < sum(g["rewards"]) < 16
            c["groups"] += 1
            for n, f in zip(g["lengths"], g["finish"], strict=True):
                c["tokens"] += n
                c["cut_tokens"] += n * (f == "length")
                c["answers"] += 1
                c["cut"] += f == "length"
        assert c["groups"] == 16 and c["answers"] == 256
        assert c["tokens"] - c["cut_tokens"] == m["train/response_tokens"]
        assert c["answers"] - c["cut"] == m["train/rollouts"]
        ratios.append(c["cut_tokens"] / c["tokens"])
        totals.update(c)
    return dict(totals, mean_step_cut_token_share=mean(ratios))


if __name__ == "__main__":
    assert [length_penalty(x, 20480, 4096) for x in
            (0, 16384, 18432, 20480, 21000)] == [0, 0, -.5, -1, -1]
    rows, keep, prompt = screen_records()
    for label, batch in [("screen", rows), ("selected", [r for r in rows if r["problem_id"] in keep])]:
        for cap in [20480, 32768, None]:
            result = count(batch, prompt, cap, 4096)
            print(label, cap or "64K_context", result)
    print("historical_100_updates", training_replay())

