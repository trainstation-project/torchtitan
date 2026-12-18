"""Repeat the backward pass of one rollout and report where the embedding gradient is large.

    CUDA_VISIBLE_DEVICES=k python diag_pos.py --groups <train_groups.jsonl> --i 557 --repeats 10 [--fp32] [--no-ckpt]
"""
import argparse
import json
import sys
import time

import torch

sys.path.insert(0, "/mnt/shared/shuo/rl/grpo")
import trainer as T  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--groups", required=True)
p.add_argument("--init", default="/mnt/shared/shuo/rl/grpo/init/mb3-step4800-fp32")
p.add_argument("--i", type=int, required=True)
p.add_argument("--repeats", type=int, default=10)
p.add_argument("--fp32", action="store_true")
p.add_argument("--no-ckpt", action="store_true")
p.add_argument("--truncate", type=int, default=0)
p.add_argument("--mask", action="store_true", help="explicit boolean causal mask instead of is_causal")
p.add_argument("--fa", default="", help="ROCm flash-attention library: ck or aotriton")
a = p.parse_args()

T.RANK = 0
if a.fa:
    torch.backends.cuda.preferred_rocm_fa_library(a.fa)
print("fa library", torch.backends.cuda.preferred_rocm_fa_library(), flush=True)
device = torch.device("cuda", 0)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.init)
model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32).to(device)
model.train()
model.config.use_cache = False
if not a.no_ckpt:
    model.gradient_checkpointing_enable()
s = T.load_groups(a.groups, 32768, 100257)[a.i]
seq = s["seq"][: a.truncate] if a.truncate else s["seq"]
ids = torch.tensor([seq], dtype=torch.long, device=device)
n = len(seq) - s["n_prompt"]
cols = torch.arange(s["n_prompt"] - 1, len(seq) - 1, device=device)
keep = {}
model.model.embed_tokens.register_forward_hook(lambda m, i, o: (o.retain_grad(), keep.__setitem__("e", o))[1])
print(f"sample {a.i} len {len(seq)} n_prompt {s['n_prompt']} fp32={a.fp32} ckpt={not a.no_ckpt}", flush=True)
for rep in range(a.repeats):
    t_rep = time.time()
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.fp32):
        kw = {}
        if a.mask:
            kw["attention_mask"] = torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool, device=device).tril()[None, None]
        hidden = model.model(input_ids=ids, use_cache=False, **kw).last_hidden_state
    hidden = hidden[0, cols]
    targets = ids[0, cols + 1]
    leaf = hidden.detach().float().requires_grad_(True)
    tot = 0.0
    for b in range(0, n, 4096):
        lp, _ = T.head_logprobs(model, leaf[b : b + 4096], targets[b : b + 4096])
        lp.sum().backward()
        tot += float(lp.sum())
    hidden.backward(leaf.grad.to(hidden.dtype))
    eg = keep["e"].grad[0].float().norm(dim=-1)  # per position
    top = eg.topk(5)
    l0 = {nm.split("layers.0.")[1]: float(q.grad.double().norm()) for nm, q in model.named_parameters() if ".layers.0." in nm}
    l1 = sum(float(q.grad.double().pow(2).sum()) for nm, q in model.named_parameters() if ".layers.1." in nm) ** 0.5
    l5 = sum(float(q.grad.double().pow(2).sum()) for nm, q in model.named_parameters() if ".layers.5." in nm) ** 0.5
    emb = float(model.model.embed_tokens.weight.grad.double().norm())
    torch.cuda.synchronize()
    print(json.dumps({"rep": rep, "sec": round(time.time() - t_rep, 2), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "lp_mean": round(tot / n, 5), "embed": round(emb, 1), "L1": round(l1, 1), "L5": round(l5, 1),
                      "L0": {k: round(v, 1) for k, v in l0.items()},
                      "egrad_total": round(float(eg.norm()), 2), "egrad_median": round(float(eg.median()), 4),
                      "top_pos": [(int(p_), round(float(v), 2), tok.decode([int(ids[0, p_])])) for v, p_ in zip(top.values, top.indices)]}), flush=True)
    del hidden, leaf, lp
