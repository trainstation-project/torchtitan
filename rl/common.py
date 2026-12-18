"""Shared helpers for the RL problem pools (run with python -I; paths are absolute)."""
import collections
import json
import re
import sys

EVAL_DIR = "/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning"
PROBE = "/mnt/shared/shuo/hf/rl_probe"
SFT = "/mnt/shared/shuo/sft"
OUT = "/mnt/shared/shuo/rl"


def use_eval():
    if EVAL_DIR not in sys.path:
        sys.path.insert(0, EVAL_DIR)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def norm_key(text):
    return "".join(words(text))


def grams(text, n=8):
    w = words(text)
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


class EvalIndex:
    """8-gram index of benchmark problems; overlap = share of one benchmark problem's 8-grams found in a text."""

    def __init__(self, problems):  # [(benchmark, id, question)]
        self.sizes, self.index, self.names = [], collections.defaultdict(set), []
        for k, (b, pid, q) in enumerate(problems):
            g = grams(q)
            self.sizes.append(max(1, len(g)))
            self.names.append(f"{b}/{pid}")
            for x in g:
                self.index[x].add(k)

    def max_overlap(self, text):
        c = collections.Counter()
        for x in grams(text):
            for k in self.index.get(x, ()):
                c[k] += 1
        if not c:
            return 0.0, ""
        k, n = max(c.items(), key=lambda kv: kv[1] / self.sizes[kv[0]])
        return n / self.sizes[k], self.names[k]


def eval_problems(benches):
    """Problem statements through the eval's own loaders, without the instruction the eval appends."""
    use_eval()
    from eval.benchmark import BENCHMARKS

    out = []
    for b in benches:
        for p in BENCHMARKS[b].load():
            out.append((b, p.problem_id, p.messages[-1]["content"]))
    return out


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
