"""Gradient norm of every microbatch of one GRPO step, through trainer.py's own functions.

    CUDA_VISIBLE_DEVICES=k python diag_mb.py --groups <train_groups.jsonl> --rank k --out <dir>

Rebuilds the trainer's plan (seed = step) and, for the microbatches of rank k, reports the norm of
the summed-loss gradient, split by parameter block, and the extreme probability ratios.
"""
import argparse
import json
import os
import sys
import types

import torch

sys.path.insert(0, "/mnt/shared/shuo/rl/grpo")
import trainer as T  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--groups", required=True)
p.add_argument("--init", default="/mnt/shared/shuo/rl/grpo/init/mb3-step4800-fp32")
p.add_argument("--rank", type=int, default=0)
p.add_argument("--world", type=int, default=8)
p.add_argument("--step", type=int, default=0)
p.add_argument("--out", required=True)
p.add_argument("--token-budget", type=int, default=131072)
a = p.parse_args()

T.RANK = 0
device = torch.device("cuda", 0)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from transformers import AutoModelForCausalLM  # noqa: E402

model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32).to(device)
model.train()
model.config.use_cache = False
model.gradient_checkpointing_enable()
named = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
params = [q for _, q in named]
args = types.SimpleNamespace(nograd_token_budget=262144, token_budget=a.token_budget, head_chunk=4096,
                             pad_id=100256, clip_low=0.2, clip_high=0.28)


def block(name):
    if ".layers." in name:
        return "L" + name.split(".layers.")[1].split(".")[0]
    return "embed" if "embed" in name else "head" if "lm_head" in name else "norm"


samples = T.load_groups(a.groups, 32768, 100257)
plan = T.plan_minibatches(samples, 16, a.world, seed=a.step)
mine = [i for per_rank in plan for i in per_rank[a.rank]]
with T.ServedWeights(params):
    old_lp = T.old_logprobs(model, mine, samples, args, device)
os.makedirs(a.out, exist_ok=True)
out = open(os.path.join(a.out, f"mb-{a.rank}.jsonl"), "w")
for m, per_rank in enumerate(plan):
    for b, batch in enumerate(T.microbatches(per_rank[a.rank], samples, args.token_budget)):
        model.zero_grad(set_to_none=True)
        stats = T.accumulate_gradients(model, batch, samples, old_lp, args, device).tolist()
        sq = {}
        for name, q in named:
            if q.grad is not None:
                sq[block(name)] = sq.get(block(name), 0.0) + float(q.grad.double().pow(2).sum())
        top = sorted(sq.items(), key=lambda x: -x[1])[:4]
        rec = {"update": m, "mb": b, "batch": batch, "lens": [len(samples[i]["seq"]) for i in batch],
               "adv": [round(samples[i]["adv"], 2) for i in batch], "tokens": stats[6],
               "ratio_mean": stats[1] / stats[6], "clipped": stats[2],
               "gnorm": sum(sq.values()) ** 0.5, "top": [(k, v ** 0.5) for k, v in top]}
        out.write(json.dumps(rec) + "\n")
        out.flush()
print("done", a.rank, flush=True)
