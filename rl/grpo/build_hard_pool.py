"""Build the pool of problems that our own policy gets wrong often.

A problem of rl/math_rl_set.jsonl is kept when, over all answers of our own policy on record for it
(the rollouts of the earlier runs in rl/own_policy_outcomes.jsonl and the screen of screen.py), it has
at least `--min-answers` answers, at least one finished answer is right, and at most `--max-rate` of the
finished answers are right. "Finished" = not cut at the context limit (cut answers count neither way,
as in the rollouts). Failed requests are ignored.

    python -I build_hard_pool.py --out /mnt/shared/shuo/rl/math_rl_set_own_hard.jsonl \
        [--outcomes more_outcomes.jsonl ...] [--dry-run]
"""
import argparse
import collections
import json
import os

POOL = "/mnt/shared/shuo/rl/math_rl_set.jsonl"
OWN = "/mnt/shared/shuo/rl/own_policy_outcomes.jsonl"


def aggregate(paths):
    """problem id -> {"right", "wrong", "cut", "answers", "runs"} over every line of every file."""
    agg = collections.defaultdict(lambda: {"right": 0, "wrong": 0, "cut": 0, "answers": 0, "runs": []})
    for path in paths:
        last = {}
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("rollout_dir") == "screen":
                last[r["problem_id"]] = r  # a screened problem asked again replaces its earlier line
                continue
            add(agg, r)
        for r in last.values():
            add(agg, r)
    return agg


def add(agg, r):
    a = agg[r["problem_id"]]
    n = 0
    for reward, finish in zip(r["rewards"], r["finish"]):
        if finish == "stop":
            a["right" if reward else "wrong"] += 1
        elif finish == "length":
            a["cut"] += 1
        else:
            continue
        n += 1
    a["answers"] += n
    if n:
        a["runs"].append(r["run"])


def keep(a, max_rate, min_answers):
    done = a["right"] + a["wrong"]
    return a["answers"] >= min_answers and a["right"] >= 1 and a["right"] / done <= max_rate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--pool", default=POOL)
    p.add_argument("--outcomes", action="append", default=[], help="outcome files besides own_policy_outcomes.jsonl")
    p.add_argument("--max-rate", type=float, default=0.6)
    p.add_argument("--min-answers", type=int, default=16)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    pool = [json.loads(line) for line in open(args.pool)]
    agg = aggregate([OWN] + args.outcomes)
    rows, by_source, by_qwen, seen = [], collections.Counter(), collections.Counter(), 0
    right = done = cut = answers = 0
    for prob in pool:
        a = agg.get(prob["id"])
        if not a or not a["answers"]:
            continue
        seen += 1
        if not keep(a, args.max_rate, args.min_answers):
            continue
        rows.append({**prob, "own_policy": {k: a[k] for k in ("right", "wrong", "cut", "answers")},
                     "own_policy_runs": sorted(set(a["runs"]))})
        by_source[prob.get("source")] += 1
        by_qwen[prob.get("qwen35_9b_correct_of_4")] += 1
        right += a["right"]; done += a["right"] + a["wrong"]; cut += a["cut"]; answers += a["answers"]
    buckets = collections.Counter()
    for r in rows:
        x = r["own_policy"]["right"] / (r["own_policy"]["right"] + r["own_policy"]["wrong"])
        buckets["0.2 or less" if x <= 0.2 else "0.2-0.5" if x <= 0.5 else "above 0.5"] += 1
    stats = {
        "pool": args.pool, "pool_problems": len(pool), "problems_with_own_outcomes": seen, "kept": len(rows),
        "rule": f"at least {args.min_answers} answers on record, right at least once, right in at most "
                f"{args.max_rate:.0%} of the finished answers",
        "right_among_finished_on_record": round(right / max(done, 1), 4),
        "share_cut_on_record": round(cut / max(answers, 1), 4),
        "by_right_rate": dict(buckets), "by_source": dict(by_source),
        "by_qwen35_9b_correct_of_4": {str(k): v for k, v in sorted(by_qwen.items(), key=lambda kv: str(kv[0]))},
        "outcome_files": [OWN] + args.outcomes,
    }
    print(json.dumps(stats, indent=1))
    if args.dry_run:
        return
    with open(args.out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(args.out + ".tmp", args.out)
    with open(os.path.splitext(args.out)[0] + "_stats.json", "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
