"""Gradient of sum_t log p(token_t) for one rollout under several attention paths, compared with fp32.

    CUDA_VISIBLE_DEVICES=k python diag_cos.py --groups <train_groups.jsonl> --i 135

Paths: fp32 (reference, math attention), bf16 with an explicit causal mask (AOTriton), bf16 with the CK
library, bf16 with the is_causal flag (AOTriton, the default). Prints cosine and norm ratio per block.
"""
import argparse
import sys
import time

import torch

sys.path.insert(0, "/mnt/shared/shuo/rl/grpo")
import trainer as T  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--groups", required=True)
p.add_argument("--init", default="/mnt/shared/shuo/rl/grpo/init/mb3-step4800-fp32")
p.add_argument("--i", type=int, required=True)
a = p.parse_args()
T.RANK = 0
device = torch.device("cuda", 0)
torch.backends.cuda.matmul.allow_tf32 = True
from transformers import AutoModelForCausalLM  # noqa: E402

model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32).to(device)
model.train()
model.config.use_cache = False
model.gradient_checkpointing_enable()
s = T.load_groups(a.groups, 32768, 100257)[a.i]
ids = torch.tensor([s["seq"]], dtype=torch.long, device=device)
L = ids.shape[1]
n = L - s["n_prompt"]
cols = torch.arange(s["n_prompt"] - 1, L - 1, device=device)
named = list(model.named_parameters())


def group(name):
    if ".layers.0.self_attn.q_proj" in name or ".layers.0.self_attn.k_proj" in name:
        return "L0.qk"
    if ".layers.0." in name:
        return "L0.rest"
    if ".layers." in name:
        li = int(name.split(".layers.")[1].split(".")[0])
        return "L1" if li == 1 else "L2-9" if li < 10 else "L10-29" if li < 30 else "L30-39"
    return "embed" if "embed" in name else "head" if "lm_head" in name else "norm"


def grad(path):
    model.zero_grad(set_to_none=True)
    torch.backends.cuda.preferred_rocm_fa_library("ck" if path == "ck" else "aotriton")
    kw = {}
    if path == "mask":
        kw["attention_mask"] = torch.ones(L, L, dtype=torch.bool, device=device).tril()[None, None]
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=path != "fp32"):
        hidden = model.model(input_ids=ids, use_cache=False, **kw).last_hidden_state
    hidden = hidden[0, cols]
    targets = ids[0, cols + 1]
    leaf = hidden.detach().float().requires_grad_(True)
    tot = 0.0
    for b in range(0, n, 4096):
        lp, _ = T.head_logprobs(model, leaf[b : b + 4096], targets[b : b + 4096])
        lp.sum().backward()
        tot += float(lp.detach().sum())
    hidden.backward(leaf.grad.to(hidden.dtype))
    torch.cuda.synchronize()
    return {nm: q.grad.detach().clone() for nm, q in named}, tot / n, time.time() - t0


ref, lp_ref, _ = grad("fp32")
print(f"sample {a.i} len {L}; fp32 lp_mean {lp_ref:.6f}", flush=True)
order = ["embed", "L0.qk", "L0.rest", "L1", "L2-9", "L10-29", "L30-39", "norm", "head"]
for path in ("mask", "mask", "ck", "ck", "flag", "flag"):
    g, lp, sec = grad(path)
    dot, nr, ng = {}, {}, {}
    for nm, _ in named:
        k = group(nm)
        x, y = g[nm].double().flatten(), ref[nm].double().flatten()
        dot[k] = dot.get(k, 0.0) + float(x @ y); nr[k] = nr.get(k, 0.0) + float(y @ y); ng[k] = ng.get(k, 0.0) + float(x @ x)
    tot = (sum(dot.values()) / (sum(nr.values()) ** 0.5 * sum(ng.values()) ** 0.5), (sum(ng.values()) / sum(nr.values())) ** 0.5)
    print(f"{path:5s} lp_mean {lp:.6f} ({sec:.1f}s) all: cos {tot[0]:.4f} norm x{tot[1]:.3f} | " + " | ".join(
        f"{k} {dot[k] / (nr[k] ** 0.5 * ng[k] ** 0.5):.3f} x{(ng[k] / nr[k]) ** 0.5:.2f}" for k in order), flush=True)
    del g
