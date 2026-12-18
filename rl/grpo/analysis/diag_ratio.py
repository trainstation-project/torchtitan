"""Tail of the per-token probability ratio between two forward passes of the same rollouts.

old: served weights (bf16 rounding of the master weights), no-grad batching.
new: master weights plus a perturbation of size eps (sign of a random number per weight, which stands
     for a few optimizer steps of that size), training batching.

    CUDA_VISIBLE_DEVICES=k python diag_ratio.py --groups <train_groups.jsonl> --update 3 --eps 0,1e-6,3e-6
"""
import argparse
import math
import sys

import torch

sys.path.insert(0, "/mnt/shared/shuo/rl/grpo")
import trainer as T  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--groups", required=True)
p.add_argument("--init", default="/mnt/shared/shuo/rl/grpo/init/mb3-step4800-fp32")
p.add_argument("--step", type=int, default=0)
p.add_argument("--update", type=int, default=3, help="minibatch index within the step")
p.add_argument("--eps", default="0,1e-6,3e-6")
p.add_argument("--seeds", default="1")
p.add_argument("--nograd-budget", type=int, default=131072)
p.add_argument("--token-budget", type=int, default=98304)
p.add_argument("--fa", default="ck")
p.add_argument("--save", default="")
a = p.parse_args()

T.RANK = 0
torch.backends.cuda.preferred_rocm_fa_library(a.fa)
device = torch.device("cuda", 0)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.init)
model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32).to(device)
model.train()
model.config.use_cache = False
args = argparse.Namespace(pad_id=100256, eos_id=100257, head_chunk=4096, nograd_token_budget=a.nograd_budget)
samples = T.load_groups(a.groups, 32768, 100257)
plan = T.plan_minibatches(samples, 16, 8, seed=a.step)
per_rank = plan[a.update]
mine = [i for r in per_rank for i in r]
max_pairs = int(85.0 * 2**30 / (model.config.num_attention_heads * 2))
params = list(model.parameters())
print(f"update {a.update + 1}: {len(mine)} rollouts, {sum(len(samples[i]['seq']) - samples[i]['n_prompt'] for i in mine) / 1e6:.2f}M tokens",
      flush=True)

backup = [q.data.cpu().clone() for q in params]  # on the host: the GPU is shared with the rollout server
for q in params:
    q.data.copy_(q.data.to(torch.bfloat16).to(torch.float32))  # the served weights
old, old2 = {}, {}
for r in per_rank:
    old.update(T.old_logprobs(model, r, samples, args, device))
for r in per_rank:
    old2.update(T.old_logprobs(model, r, samples, args, device))
for q, b in zip(params, backup):
    q.data.copy_(b.to(device))
print("old computed twice: max abs difference", max(float((old[i] - old2[i]).abs().max()) for i in mine), flush=True)


@torch.no_grad()
def new_logprobs():
    out = {}
    for r in per_rank:
        for batch in T.microbatches(r, samples, a.token_budget, max_pairs):
            hidden, targets, counts = T.hidden_of_response_tokens(model, batch, samples, args.pad_id, device)
            parts = []
            for s in range(0, hidden.shape[0], args.head_chunk):
                lp, _ = T.head_logprobs(model, hidden[s : s + args.head_chunk], targets[s : s + args.head_chunk])
                parts.append(lp)
            lp = torch.cat(parts).cpu()
            pos = 0
            for i, n in zip(batch, counts):
                out[i] = lp[pos : pos + n]
                pos += n
    return out


def report(name, new):
    d = torch.cat([new[i] - old[i] for i in mine])
    adv = torch.cat([torch.full((len(old[i]),), samples[i]["adv"]) for i in mine])
    owner = torch.cat([torch.full((len(old[i]),), i) for i in mine])
    where = torch.cat([torch.arange(len(old[i])) for i in mine])
    oldc = torch.cat([old[i] for i in mine])
    ratio = torch.exp(d.clamp(-10, 10))
    neg = adv < 0
    line = [f"{name}: tokens {d.numel()} mean ratio {float(ratio.mean()):.5f}",
            f"outside clip {float(((ratio > 1.28) | (ratio < 0.8)).float().mean()):.5f}"]
    for th in (1.28, 3.0, 10.0, 100.0, 1000.0):
        line.append(f"r>{th:g}: {int((ratio > th).sum())} (A<0: {int(((ratio > th) & neg).sum())})")
    print("  ".join(line), flush=True)
    live = neg & (ratio > 1.28)
    w = (ratio * adv.abs())[live]
    print(f"   unclipped side (A<0, r>1.28): sum r|A| = {float(w.sum()):.1f}; with r capped at 3: "
          f"{float((ratio.clamp(max=3) * adv.abs())[live & (ratio <= 3)].sum()):.1f}; at 10: "
          f"{float((ratio * adv.abs())[live & (ratio <= 10)].sum()):.1f}; sum |A| of all tokens {float(adv.abs().sum()):.0f}")
    score = torch.where(neg, ratio * adv.abs(), torch.zeros_like(ratio))
    for j in torch.topk(score, 6).indices.tolist():
        i, t = int(owner[j]), int(where[j])
        s = samples[i]
        at = s["n_prompt"] + t
        ctx = tok.decode(s["seq"][max(0, at - 12) : at]).replace("\n", "\\n")
        print(f"   sample {i} len {len(s['seq'])} token {t}/{len(old[i])} adv {s['adv']:+.2f} old {float(oldc[j]):.3f} "
              f"new {float(oldc[j] + d[j]):.3f} ratio {float(ratio[j]):.1f} token {tok.decode([s['seq'][at]])!r} after {ctx[-60:]!r}",
              flush=True)
    return d


results = {}
for eps in [float(x) for x in a.eps.split(",")]:
    for seed in ([0] if eps == 0 else [int(x) for x in a.seeds.split(",")]):
        if eps > 0:
            g = torch.Generator(device=device).manual_seed(seed)
            for q, b in zip(params, backup):
                q.data.copy_(b.to(device) + eps * torch.sign(torch.randn(b.shape, generator=g, device=device)))
        results[(eps, seed)] = report(f"eps {eps:g} seed {seed}", new_logprobs())
for q, b in zip(params, backup):
    q.data.copy_(b.to(device))
again = report("eps 0 again", new_logprobs())
print("new (eps 0) computed twice: max abs difference", float((again - results[(0.0, 0)]).abs().max()))
if a.save:
    torch.save({"results": results, "mine": mine, "old": old}, a.save)
print("peak GiB", torch.cuda.max_memory_allocated() / 2**30, math.nan)
