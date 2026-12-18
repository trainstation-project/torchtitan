"""Replay shorter total context limits on the fixed 64K four-sample screening prefix."""
import json
from collections import Counter
from loss_weighting import contrast
from token_yield import SCREEN, read

def load_answers():
    fixed = {x["problem_id"] for x in contrast()}
    n = json.loads((SCREEN / "DONE.json").read_text())["prefix"]
    groups = [{} for _ in range(n)]
    for path in SCREEN.glob("attempts-*.jsonl"):
        for a in read(path):
            if a["index"] >= n:
                continue
            assert groups[a["index"]].setdefault(a["slot"], a) == a
    outcomes = sorted(read(SCREEN / "outcomes.jsonl"), key=lambda x: x["index"])[:n]
    for i, g in enumerate(groups):
        assert set(g) == set(range(4))
        assert len({a["prompt_tokens"] for a in g.values()}) == 1
        for j, a in g.items():
            x = outcomes[i]
            assert a["problem_id"] == x["problem_id"]
            assert (a["length"], a["reward"], a["finish"]) == (x["lengths"][j], x["rewards"][j], x["finish"][j])
            assert 0 < a["length"] <= 65536 - a["prompt_tokens"]
            assert a["finish"] == "stop" or (a["finish"] == "length" and a["length"] + a["prompt_tokens"] == 65536 and not a["reward"])
    return [[g[j] for j in range(4)] for g in groups], fixed

def replay(g, ctx):
    budget = ctx - g[0]["prompt_tokens"]
    valid = [a for a in g if a["finish"] == "stop" and a["length"] <= budget]
    right = sum(a["reward"] for a in valid)
    wrong = len(valid) - right
    mixed = 0 < right < len(g)
    both = bool(right and wrong)
    return Counter(prompts=1, answers=len(g), correct=right, wrong=wrong, cut=len(g)-len(valid),
                   mixed=int(mixed), contrast=int(both), pos_only=int(mixed and not both),
                   generated=sum(min(a["length"], budget) for a in g),
                   loss=sum(a["length"] for a in valid) if mixed else 0,
                   cut_tokens=(len(g)-len(valid))*budget,
                   exact_cap=sum(a["length"]==budget for a in valid))

def review(groups, fixed, k):
    by_pool = {name: Counter() for name in ("all", "fixed", "reselected")}
    for g in groups:
        r = replay(g, k*1024)
        by_pool["all"].update(r)
        if g[0]["problem_id"] in fixed:
            by_pool["fixed"].update(r)
            assert r["contrast"] or k < 64
        if r["contrast"]:
            by_pool["reselected"].update(r)
    for x in by_pool.values():
        x["yield_pct"] = round(100*x["loss"]/x["generated"], 2)
        x["cut_pct"] = round(100*x["cut"]/x["answers"], 2)
        x["mean_generated"] = round(x["generated"]/x["answers"], 2)
    assert by_pool["fixed"]["prompts"] == len(fixed)
    assert by_pool["fixed"]["contrast"] == by_pool["reselected"]["prompts"]
    return by_pool

def split_review(groups):
    # Equal weight per qualifying pair across all six splits. Hold out two distinct samples.
    from itertools import combinations
    caps = (32, 48, 64)
    pools = {(a,b):Counter() for a in caps for b in caps}
    for g in groups:
        for train in combinations(range(4), 2):
            sel = [g[j] for j in train]
            if sum(a["reward"] for a in sel) != 1 or any(a["finish"] != "stop" for a in sel):
                continue
            hold = [a for j, a in enumerate(g) if j not in train]
            assert len(hold)==2
            need = max(a["prompt_tokens"]+a["length"] for a in sel)
            for b in caps:
                v = replay(hold, b*1024)
                for a in caps:
                    if a*1024 >= need:
                        pools[a,b].update(v)
    out = {}
    for (a,b), x in pools.items():
        assert x["answers"] == x["correct"]+x["wrong"]+x["cut"]
        out[f"screen{a}_hold{b}"] = dict(
            pairs=x["prompts"], mean_generated=round(x["generated"]/x["answers"], 1),
            correct_pct=round(100*x["correct"]/x["answers"], 2),
            cut_pct=round(100*x["cut"]/x["answers"], 2),
            cut_token_pct=round(100*x["cut_tokens"]/x["generated"], 2),
            contrast_pair_pct=round(100*x["contrast"]/x["prompts"], 2))
    return out

if __name__ == "__main__":
    groups, fixed = load_answers()
    result = {k: review(groups, fixed, k) for k in (32, 40, 48, 64)}
    result["holdout"] = split_review(groups)
    print(json.dumps(result, indent=2))
