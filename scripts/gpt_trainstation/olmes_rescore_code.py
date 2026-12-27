"""Re-run the code tests on saved OLMES generations (HumanEval, MBPP).

OLMES runs the tests from threads inside the generation process, which fails
with newer filelock releases ("os.fork is unsafe ..."). The generations are
saved, so this scores them again in a clean process with OLMES's own
executor. Writes rescored.json next to each predictions file.

    python olmes_rescore_code.py <olmes output dir> [...]
"""
import ast, glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor

from oe_eval.metrics.code_evals.code_eval_routes import _compile_task
from oe_eval.metrics.code_evals.code_execution_local import check_correctness


def one(a):
    key, completion, test = a
    r = check_correctness(*_compile_task(key, completion, test, 3, report_errors=False))
    return key, r["exec_result"]


def jobs(d):
    pred = glob.glob(d + "/task-*-predictions.jsonl")[0]
    task = os.path.basename(pred).split("-")[2]
    docs = {}
    for l in open(pred.replace("predictions", "requests")):
        r = json.loads(l)
        docs[r["doc_id"]] = r["doc"]
    for l in open(pred):
        p = json.loads(l)
        doc = docs[p["doc_id"]]
        for i, mo in enumerate(p["model_output"]):
            c = mo["continuation"]
            if task == "codex_humaneval":
                yield (d, p["doc_id"], i), doc["prompt"] + c, doc["test"] + f"\ncheck({doc['entry_point']})"
            else:
                tl = doc["test_list"]
                yield (d, p["doc_id"], i), c, "\n".join(ast.literal_eval(tl) if isinstance(tl, str) else tl)


if __name__ == "__main__":
    todo = [j for d in sys.argv[1:] for j in jobs(d.rstrip("/"))]
    with ThreadPoolExecutor(os.cpu_count()) as pool:  # each test runs in its own child process
        res = list(pool.map(one, todo))
    for d in sys.argv[1:]:
        d = d.rstrip("/")
        mine = [(k, v) for k, v in res if k[0] == d]
        counts = {}
        for _, v in mine:
            counts[v] = counts.get(v, 0) + 1
        qs = {k[1] for k, _ in mine}
        solved = {k[1] for k, v in mine if v == "passed"}
        out = {"pass_at_1": counts.get("passed", 0) / len(mine), "any_pass": len(solved) / len(qs),
               "questions": len(qs), "samples": len(mine), "outcomes": counts}
        json.dump(out, open(d + "/rescored.json", "w"), indent=1)
        print(d, out)
