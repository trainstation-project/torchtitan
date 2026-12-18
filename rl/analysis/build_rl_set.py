"""Final RL math set from the Qwen 3.5 9B pass-rate runs at 32,768 context.

    <eval venv python> analysis/build_rl_set.py [--write]

Keeps a candidate when at least 1 of its 4 samples is correct (a sample that hit the context limit is
wrong); all-correct problems stay. Only problems with all 4 samples present are considered.
"""
import collections
import json
import sys

sys.path.insert(0, "/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning")
from benchmarks.aime import is_correct  # noqa: E402

RL = "/mnt/shared/shuo/rl"
cand = {}
order = []
for line in open(f"{RL}/math_order.jsonl"):
    r = json.loads(line)
    cand[r["id"]] = r
    order.append(r["id"])
res = collections.defaultdict(dict)
tok = collections.defaultdict(dict)
for bench in ("rl_math", "rl_math_b"):
    try:
        f = open(f"{RL}/passrate32k/qwen3.5-9b/{bench}/samples.jsonl")
    except FileNotFoundError:
        continue
    for line in f:
        s = json.loads(line)
        pid, k = s["problem_id"], s["sample_idx"]
        if k in res[pid]:
            continue
        ok = s["finish_reason"] == "stop" and is_correct(s.get("content") or "", str(cand[pid]["answer"]))[0]
        res[pid][k] = bool(ok)
        tok[pid][k] = s.get("completion_tokens")
done = [p for p in order if len(res.get(p, {})) == 4]
hist = collections.Counter(sum(res[p].values()) for p in done)
by = collections.defaultdict(collections.Counter)
for p in done:
    src = cand[p]["source"]
    src = src.split("/")[0] if src.startswith("cascade") else src
    n = sum(res[p].values())
    by[src]["n"] += 1
    by[src]["kept"] += n > 0
    by[src]["all4"] += n == 4
kept = [p for p in done if sum(res[p].values()) > 0]
print(f"complete {len(done)}  kept {len(kept)} ({len(kept) / max(len(done), 1):.1%})  correct-count histogram {dict(sorted(hist.items()))}")
for src, c in sorted(by.items(), key=lambda x: -x[1]["n"]):
    print(f"  {src:50s} n={c['n']:5d} kept={c['kept']:5d} ({c['kept'] / c['n']:.0%}) all-correct={c['all4'] / c['n']:.0%}")
if "--write" in sys.argv:
    with open(f"{RL}/math_rl_set.jsonl", "w") as f:
        for p in kept:
            r = cand[p]
            f.write(json.dumps({"id": p, "source": r["source"], "question": r["question"], "answer": str(r["answer"]),
                                "qwen35_9b_correct_of_4": sum(res[p].values()),
                                "qwen35_9b_tokens": [tok[p][k] for k in sorted(tok[p])]}) + "\n")
    json.dump({"candidates_evaluated": len(done), "kept": len(kept), "histogram": dict(sorted(hist.items())),
               "by_source": {k: dict(v) for k, v in by.items()}}, open(f"{RL}/math_rl_set_stats.json", "w"), indent=1)
    print("wrote", f"{RL}/math_rl_set.jsonl")
