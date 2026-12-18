"""Per-rollout gradient norms of sum_t log p(token_t) for the rollouts of one GRPO step.

    CUDA_VISIBLE_DEVICES=k python diag_grad.py --groups <train_groups.jsonl> --shard k --of 8 --out <dir>
        [--fp32] [--only i,j,...] [--no-ckpt]

One rollout per backward pass, through the same code path as trainer.py (bf16 autocast trunk, fp32
head, activation checkpointing) unless --fp32 is given. Writes one JSON line per rollout with the
norm of the gradient split by parameter block.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/mnt/shared/shuo/rl/grpo")
import trainer as T  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--groups", required=True)
p.add_argument("--init", default="/mnt/shared/shuo/rl/grpo/init/mb3-step4800-fp32")
p.add_argument("--shard", type=int, default=0)
p.add_argument("--of", type=int, default=1)
p.add_argument("--out", required=True)
p.add_argument("--fp32", action="store_true")
p.add_argument("--no-ckpt", action="store_true")
p.add_argument("--only", default="")
p.add_argument("--tag", default="bf16")
args = p.parse_args()

T.RANK = 0
device = torch.device("cuda", 0)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from transformers import AutoModelForCausalLM  # noqa: E402

model = AutoModelForCausalLM.from_pretrained(args.init, dtype=torch.float32).to(device)
model.train()
model.config.use_cache = False
if not args.no_ckpt:
    model.gradient_checkpointing_enable()
named = [(n, q) for n, q in model.named_parameters() if q.requires_grad]


def block(name):
    if ".layers." in name:
        return "L" + name.split(".layers.")[1].split(".")[0]
    if "embed" in name:
        return "embed"
    if "lm_head" in name:
        return "head"
    return "norm"


samples = T.load_groups(args.groups, 32768, 100257)
todo = [int(x) for x in args.only.split(",")] if args.only else [i for i in range(len(samples)) if i % args.of == args.shard]
os.makedirs(args.out, exist_ok=True)
out = open(os.path.join(args.out, f"{args.tag}-{args.shard}.jsonl"), "w")
for i in todo:
    s = samples[i]
    t0 = time.time()
    model.zero_grad(set_to_none=True)
    batch = [i]
    longest = len(s["seq"])
    ids = torch.tensor([s["seq"]], dtype=torch.long, device=device)
    n = longest - s["n_prompt"]
    cols = torch.arange(s["n_prompt"] - 1, longest - 1, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.fp32):
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    hidden = hidden[0, cols]
    targets = ids[0, cols + 1]
    leaf = hidden.detach().float().requires_grad_(True)
    lps = []
    for a in range(0, n, 4096):
        lp, _ = T.head_logprobs(model, leaf[a : a + 4096], targets[a : a + 4096])
        lp.sum().backward()
        lps.append(lp.detach())
    lp = torch.cat(lps)
    hgrad = leaf.grad
    hidden.backward(hgrad.to(hidden.dtype))
    sq = {}
    for name, q in named:
        if q.grad is not None:
            sq[block(name)] = sq.get(block(name), 0.0) + float(q.grad.double().pow(2).sum())
    total = sum(sq.values()) ** 0.5
    rec = {
        "i": i, "group": s["group"], "adv": s["adv"], "n": n, "n_prompt": s["n_prompt"],
        "lp_mean": float(lp.mean()), "lp_min": float(lp.min()),
        "hidden_absmax": float(hidden.detach().abs().max()), "hgrad_norm": float(hgrad.double().norm()),
        "gnorm": total, "blocks": {k: v ** 0.5 for k, v in sq.items()}, "sec": time.time() - t0,
    }
    out.write(json.dumps(rec) + "\n")
    out.flush()
    del hidden, leaf, lp, lps, hgrad, ids
print("done", args.shard, len(todo), flush=True)
