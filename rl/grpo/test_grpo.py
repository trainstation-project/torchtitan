"""Checks of the GRPO trainer against reference implementations, on CPU with a tiny Granite model.

    PYTHONPATH=/mnt/shared/shuo/torchtitan <sft python> test_grpo.py
"""
import argparse
import json
import os
import random
import sys
import tempfile
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trainer as T  # noqa: E402

torch.manual_seed(0)
random.seed(0)
ARGS = argparse.Namespace(pad_id=3, eos_id=2, head_chunk=7, clip_low=0.2, clip_high=0.28, token_budget=64,
                          nograd_token_budget=100, max_len=64, check_rollouts=8,
                          max_attempts=5, agree_block=0.10, agree_total=0.03, agree_logprob=1e-3, clip_c=10.0)
DEV = torch.device("cpu")
results = []


def all_batches():
    return T.microbatches(list(range(len(samples))), samples, ARGS.nograd_token_budget)


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


def tiny_model():
    from transformers import GraniteConfig, GraniteForCausalLM

    cfg = GraniteConfig(vocab_size=97, hidden_size=48, intermediate_size=96, num_hidden_layers=3,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                        logits_scaling=10.0, embedding_multiplier=12.0, attention_multiplier=0.015625,
                        residual_multiplier=0.22, tie_word_embeddings=False, pad_token_id=3, eos_token_id=2,
                        bos_token_id=2)
    m = GraniteForCausalLM(cfg).float()
    with torch.no_grad():  # a sharper, non-degenerate output distribution
        m.lm_head.weight.mul_(30.0)
    return m


def make_groups(path, n_groups=5, group_size=6):
    groups = []
    for g in range(n_groups):
        prompt = [2] + [random.randrange(4, 97) for _ in range(random.randrange(3, 9))]
        rollouts = []
        for j in range(group_size):
            n = random.randrange(1, 40)
            ids = [random.randrange(4, 97) for _ in range(n)]
            finish = random.choice(["stop", "stop", "length"])
            if finish == "stop" and j % 2 == 0:
                ids.append(2)  # some servers return the EOS, some do not
            rollouts.append({"ids": ids, "reward": int(j % 3 == g % 3), "finish": finish})
        groups.append({"problem_id": f"g{g}", "prompt_ids": prompt, "rollouts": rollouts})
    with open(path, "w") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")
    return groups


def reference_logprobs(model, sample):
    """One sequence alone through the stock HF forward (its own logits scaling, no padding, no chunking)."""
    ids = torch.tensor([sample["seq"]])
    logits = model(input_ids=ids).logits[0]
    logp = torch.log_softmax(logits.float(), -1)
    pos = torch.arange(sample["n_prompt"] - 1, len(sample["seq"]) - 1)
    return logp[pos, ids[0, pos + 1]]


def grads_of(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])


# ---- 1. loss and log-probs against torchtitan's RL library
try:
    from torchtitan.components.loss import compute_logprobs
    from torchtitan.experiments.rl.losses.dapo import DAPOLoss

    logits = (torch.randn(50, 97) * 3).requires_grad_(True)
    labels = torch.randint(0, 97, (50,))
    old = torch.log_softmax(torch.randn(50, 97) * 3, -1).gather(1, labels[:, None]).squeeze(1)
    adv = torch.randn(50)
    mask = torch.rand(50) > 0.3
    ref_loss, ref_metrics = DAPOLoss(DAPOLoss.Config(ratio_clip_low=0.2, ratio_clip_high=0.28))(
        logits, labels, float(mask.sum()), generator_logprobs=old, advantages=adv * mask, loss_mask=mask)
    (ref_grad,) = torch.autograd.grad(ref_loss, logits)
    lp = torch.log_softmax(logits, -1).gather(1, labels[:, None]).squeeze(1)
    tl, ratio, clipped, _ = T.clipped_surrogate(lp[mask], old[mask], adv[mask], 0.2, 0.28, 1e9)  # bound c out of reach
    mine = tl.sum() / mask.sum()
    (my_grad,) = torch.autograd.grad(mine, logits)
    check("loss equals torchtitan DAPOLoss", torch.allclose(mine, ref_loss, atol=1e-6), f"{float(mine):.6f} vs {float(ref_loss):.6f}")
    check("loss gradient equals torchtitan DAPOLoss", torch.allclose(my_grad, ref_grad, atol=1e-7))
    # dual clip: a literal transcription of verl's compute_policy_loss (clip_ratio_c)
    lp2 = (old + torch.randn(50) * 2.0).requires_grad_(True)  # log-ratios up to several nats
    adv2 = torch.randn(50)
    r2 = torch.exp(torch.clamp(lp2 - old, min=-20.0, max=20.0))
    pg1 = -adv2 * r2
    pg2 = -adv2 * torch.clamp(r2, 1 - 0.2, 1 + 0.28)
    c1 = torch.maximum(pg1, pg2)
    verl = torch.where(adv2 < 0, torch.min(-adv2 * 3.0, c1), c1)
    (verl_grad,) = torch.autograd.grad(verl.sum(), lp2)
    tl2, ratio2, _, capped2 = T.clipped_surrogate(lp2, old, adv2, 0.2, 0.28, 3.0)
    (dual_grad,) = torch.autograd.grad(tl2.sum(), lp2)
    held = (adv2 < 0) & (ratio2 > 3.0)
    check("dual clip: loss and gradient equal the verl formula",
          torch.allclose(tl2, verl, atol=1e-6) and torch.allclose(dual_grad, verl_grad, atol=1e-6))
    check("dual clip: tokens with A < 0 and ratio above c are held, and get no gradient",
          bool((capped2 == held).all()) and int(held.sum()) > 0 and float(dual_grad[held].abs().max()) == 0.0
          and float(dual_grad[(adv2 < 0) & (ratio2 > 1.28) & ~held].abs().min()) > 0.0, f"{int(held.sum())} of 50 tokens held")
    clip_frac = ((ratio - clipped).abs() > 1e-6).float().sum() / mask.sum()
    check("clip fraction equals torchtitan metric", torch.allclose(clip_frac, ref_metrics["loss/ratio_clipped_frac"], atol=1e-6),
          f"{float(clip_frac):.3f}")
    ref_lp, ref_ent = compute_logprobs(logits.detach(), labels, return_entropy=True)
    fake = types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=torch.eye(97)), config=types.SimpleNamespace(logits_scaling=1.0))
    my_lp, my_ent = T.head_logprobs(fake, logits.detach(), labels, want_entropy=True)
    check("log-probs equal torchtitan compute_logprobs", torch.allclose(my_lp, ref_lp, atol=1e-5))
    check("entropy equals torchtitan compute_logprobs", torch.allclose(my_ent, ref_ent, atol=1e-4))

    from torchtitan.experiments.rl.rollout.advantage import AdvantageEstimator

    est = AdvantageEstimator(AdvantageEstimator.Config(should_std_normalize=True))
    for rewards in ([1, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 1], [0.0] * 15 + [1.0]):
        group = types.SimpleNamespace(rollouts=[types.SimpleNamespace(reward=r) for r in rewards])
        check(f"advantage equals torchtitan for {sum(rewards)}/{len(rewards)}",
              torch.allclose(torch.tensor(T.group_advantages([float(r) for r in rewards])), torch.tensor(est(group)), atol=1e-9))
except ImportError as e:
    check("torchtitan reference import", False, str(e))

# ---- 2. data handling
tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "train_groups.jsonl")
groups = make_groups(path)
samples = T.load_groups(path, ARGS.max_len, ARGS.eos_id)
flat = [(g, r) for g in groups for r in g["rollouts"]]
ok = len(samples) == len(flat)
for s, (g, r) in zip(samples, flat):
    want = g["prompt_ids"] + r["ids"] + ([2] if r["finish"] == "stop" and r["ids"][-1] != 2 else [])
    ok &= s["seq"] == want and s["n_prompt"] == len(g["prompt_ids"])
check("sequences = prompt + answer, EOS appended exactly when the answer stopped without one", ok)
check("advantages sum to zero within each group",
      all(abs(sum(s["adv"] for s in samples if s["group"] == g)) < 1e-6 for g in range(len(groups))))
plan = T.plan_minibatches(samples, mb_prompts=2, world=3, seed=1)
seen = sorted(i for mb in plan for r in mb for i in r)
check("every rollout is in exactly one minibatch and rank", seen == list(range(len(samples))), f"{len(plan)} minibatches")
check("a group is never split across minibatches",
      all(len({m for m, mb in enumerate(plan) for r in mb for i in r if samples[i]["group"] == g}) == 1 for g in range(len(groups))))
mbs = T.microbatches(list(range(len(samples))), samples, ARGS.token_budget)
check("microbatches respect the padded token budget and cover everything",
      sorted(i for b in mbs for i in b) == list(range(len(samples)))
      and all(len(b) * max(len(samples[i]["seq"]) for i in b) <= ARGS.token_budget for b in mbs), f"{len(mbs)} microbatches")

# ---- 3. log-probs and gradient against the plain HF forward
model = tiny_model()
model.train()
params = list(model.parameters())
old_lp = T.old_logprobs(model, all_batches(), samples, ARGS, DEV)
with torch.no_grad():
    ref = [reference_logprobs(model, s) for s in samples]
err = max(float((old_lp[i] - ref[i]).abs().max()) for i in range(len(samples)))
check("padded, batched, chunked log-probs equal one-sequence HF forward", err < 2e-4, f"max abs diff {err:.2e}")
check("log-prob count equals response length", all(len(old_lp[i]) == len(s["seq"]) - s["n_prompt"] for i, s in enumerate(samples)))

capped = T.microbatches(list(range(len(samples))), samples, 10**9, max_pairs=3 * max(len(x["seq"]) for x in samples) ** 2)
check("microbatches respect the attention-pair cap and cover everything",
      sorted(i for b in capped for i in b) == list(range(len(samples)))
      and all(len(b) * max(len(samples[i]["seq"]) for i in b) ** 2 <= 3 * max(len(x["seq"]) for x in samples) ** 2 for b in capped)
      and len(capped) > 1)

# old policy = perturbed log-probs, so that the ratio and the clipping are active
old_shift = {i: old_lp[i] + 0.35 * torch.randn_like(old_lp[i]) for i in old_lp}
denom = sum(len(s["seq"]) - s["n_prompt"] for s in samples)
model.zero_grad()
loss_ref = 0.0
for i, s in enumerate(samples):
    lp = reference_logprobs(model, s)
    tl, _, _, _ = T.clipped_surrogate(lp, old_shift[i], torch.full_like(lp, s["adv"]), ARGS.clip_low, ARGS.clip_high, ARGS.clip_c)
    loss_ref = loss_ref + tl.sum()
(loss_ref / denom).backward()
g_ref = grads_of(model).clone()

for world in (1, 3):
    plan1 = T.plan_minibatches(samples, mb_prompts=len(groups), world=world, seed=0)  # one minibatch
    total = None
    stats = torch.zeros(T.N_STATS, dtype=torch.float64)
    for rank in range(world):
        model.zero_grad()
        for batch in T.microbatches(plan1[0][rank], samples, ARGS.token_budget):
            T.add_stats(stats, T.accumulate_gradients(model, batch, samples, old_shift, ARGS, DEV))
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
        total = g if total is None else total + g
    total = total / denom
    rel = float((total - g_ref).norm() / g_ref.norm())
    check(f"gradient ({world} rank(s), microbatches, chunked head) equals plain autograd", rel < 1e-4, f"relative error {rel:.2e}")
    check(f"summed loss ({world} rank(s)) equals reference", abs(stats[0].item() / denom - float(loss_ref) / denom) < 1e-5)
    check(f"token count ({world} rank(s))", int(stats[6].item()) == denom)

# ---- 3b. the same gradient with activation checkpointing, as the real run uses it
model.gradient_checkpointing_enable()
plan1 = T.plan_minibatches(samples, mb_prompts=len(groups), world=1, seed=0)
model.zero_grad()
for batch in T.microbatches(plan1[0][0], samples, ARGS.token_budget):
    T.accumulate_gradients(model, batch, samples, old_shift, ARGS, DEV)
rel = float((grads_of(model) / denom - g_ref).norm() / g_ref.norm())
check("gradient with activation checkpointing equals plain autograd", rel < 1e-4, f"relative error {rel:.2e}")
lp_ckpt = T.old_logprobs(model, all_batches(), samples, ARGS, DEV)
check("no-grad log-probs unchanged by activation checkpointing",
      max(float((lp_ckpt[i] - old_lp[i]).abs().max()) for i in old_lp) < 1e-5)

# ---- 3c. embedding and first block frozen (the real run's setting): same gradient for the rest
frozen = [model.model.embed_tokens, model.model.layers[0]]
for mod in frozen:
    mod.requires_grad_(False)
model.zero_grad(set_to_none=True)
for batch in T.microbatches(plan1[0][0], samples, ARGS.token_budget):
    T.accumulate_gradients(model, batch, samples, old_shift, ARGS, DEV)
pos, num, den, frozen_clean, n_trainable = 0, 0.0, 0.0, True, 0
for p in params:
    ref = g_ref[pos : pos + p.numel()]
    pos += p.numel()
    if p.requires_grad:
        n_trainable += 1
        num += float((p.grad.flatten() / denom - ref).pow(2).sum())
        den += float(ref.pow(2).sum())
    else:
        frozen_clean = frozen_clean and p.grad is None
rel = (num / den) ** 0.5
check("with embedding and block 0 frozen the other gradients equal plain autograd", rel < 1e-4 and n_trainable > 0,
      f"relative error {rel:.2e}, {n_trainable} trainable tensors")
check("frozen parameters receive no gradient", frozen_clean)
for mod in frozen:
    mod.requires_grad_(True)
model.zero_grad(set_to_none=True)

# ---- 3d. verified computation: two agreeing computations are accepted, a wrong one is thrown away
names = {id(p): n for n, p in model.named_parameters()}
blocks = sorted({names[id(p)].rsplit(".", 1)[0] for p in params})
block_of = torch.tensor([blocks.index(names[id(p)].rsplit(".", 1)[0]) for p in params])
one = T.microbatches(list(range(len(samples))), samples, 10**9)[0]
model.zero_grad(set_to_none=True)
T.accumulate_gradients(model, one, samples, old_shift, ARGS, DEV)
g_one = grads_of(model).clone()
got, attempts = T.verified_gradients(model, one, samples, old_shift, ARGS, DEV, params, block_of, len(blocks))
check("verified gradient: accepted at the second computation and equal to a single one",
      got is not None and attempts == 2 and float((grads_of(model) - g_one).norm() / g_one.norm()) < 1e-6)
real_accumulate, calls = T.accumulate_gradients, []


def glitchy(model_, batch_, *a, **k):
    out = real_accumulate(model_, batch_, *a, **k)
    calls.append(1)
    if len(calls) in (1, 3):  # the first and the third computation come back wrong
        for p in model_.parameters():
            if p.grad is not None and p.ndim >= 2:
                p.grad.mul_(1.0 + 0.5 * len(calls))
                break
    return out


T.accumulate_gradients = glitchy
got, attempts = T.verified_gradients(model, one, samples, old_shift, ARGS, DEV, params, block_of, len(blocks))
T.accumulate_gradients = real_accumulate
check("verified gradient: wrong computations are rejected, the result is the right gradient",
      got is not None and attempts == 4 and float((grads_of(model) - g_one).norm() / g_one.norm()) < 1e-6,
      f"{attempts} computations")
real_old, passes = T.old_logprobs, []


def glitchy_old(model_, batches_, *a, **k):
    out = real_old(model_, batches_, *a, **k)
    passes.append(len(batches_))
    if len(passes) == 1:
        out[batches_[0][0]] = out[batches_[0][0]] + 0.7
    return out


T.old_logprobs = glitchy_old
upd = T.microbatches(list(range(len(samples))), samples, ARGS.token_budget)
ver, redone = T.verified_old_logprobs(model, upd, samples, ARGS, DEV)
T.old_logprobs = real_old
check("verified old log-probs: a batch with a wrong sequence is computed again and comes out right",
      redone == 1 and passes == [1] * (2 * len(upd) + 1) and sorted(ver) == list(range(len(samples)))
      and max(float((ver[i] - lp_ckpt[i]).abs().max()) for i in ver) < 1e-5, f"{len(upd)} batches")

# ---- 3e. old log-probs taken in the microbatches of the update: the first update sees ratio exactly 1
same = T.old_logprobs(model, upd, samples, ARGS, DEV)
model.zero_grad(set_to_none=True)
st = torch.zeros(T.N_STATS, dtype=torch.float64)
for b in upd:
    T.add_stats(st, T.accumulate_gradients(model, b, samples, same, ARGS, DEV))
check("first update: ratio exactly 1 on every token, nothing clipped",
      float(st[8]) == 0.0 and float(st[2]) == 0.0 and float(st[7]) == 0.0 and float(st[1]) == float(st[6]),
      f"max |log-ratio| {float(st[8])}")
a_, b_ = torch.tensor([1.0, 2, 3, 4, 5, 6, 7, 8, 0.5]).double(), torch.tensor([1.0, 1, 1, 1, 1, 1, 1, 1, 0.25]).double()
check("add_stats: sums, and a maximum in the last entry",
      T.add_stats(a_.clone(), b_).tolist() == [2.0, 3, 4, 5, 6, 7, 8, 9, 0.5]
      and T.add_stats(b_.clone(), a_).tolist() == [2.0, 3, 4, 5, 6, 7, 8, 9, 0.5])
model.zero_grad(set_to_none=True)

# ---- 3f. optimizer state allocated up front: weights untouched, later steps equal a new optimizer's
import copy  # noqa: E402

m_a, m_b = tiny_model(), None
m_b = copy.deepcopy(m_a)
w0 = [p.detach().clone() for p in m_a.parameters()]


def adamw(m):
    decay = [p for p in m.parameters() if p.ndim >= 2]
    rest = [p for p in m.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                             lr=1e-3, betas=(0.9, 0.98))


o_a, o_b = adamw(m_a), adamw(m_b)
T.allocate_optimizer_state(o_a, list(m_a.parameters()))
check("optimizer state allocation: weights bit-identical, moments zero, step counters zero, lr restored",
      all(torch.equal(p, w) for p, w in zip(m_a.parameters(), w0))
      and all(float(st["step"]) == 0 and not st["exp_avg"].any() and not st["exp_avg_sq"].any() for st in o_a.state.values())
      and len(o_a.state) == len(w0) and [g["lr"] for g in o_a.param_groups] == [1e-3, 1e-3]
      and all(p.grad is None for p in m_a.parameters()))
g = torch.Generator().manual_seed(5)
for _ in range(3):
    grads = [torch.randn(p.shape, generator=g) for p in m_a.parameters()]
    for m_, o_ in ((m_a, o_a), (m_b, o_b)):
        for p, gr in zip(m_.parameters(), grads):
            p.grad = gr.clone()
        o_.step()
check("optimizer state allocation: three later steps equal those of a new optimizer bit for bit",
      all(torch.equal(p, q) for p, q in zip(m_a.parameters(), m_b.parameters())))

# ---- 4. served-weight emulation restores the master weights bit for bit
before = [p.data.clone() for p in params]
with T.ServedWeights(params):
    inside_is_bf16 = all(torch.equal(p.data, p.data.to(torch.bfloat16).float()) for p in params)
    changed = any(not torch.equal(p.data, b) for p, b in zip(params, before))
check("inside ServedWeights the weights are exactly bf16-representable and differ from fp32", inside_is_bf16 and changed)
check("master weights restored bit for bit", all(torch.equal(p.data, b) for p, b in zip(params, before)))

# ---- 5. a few updates move probability towards the rewarded answers
opt = torch.optim.AdamW(params, lr=2e-4)
before_lp = T.old_logprobs(model, all_batches(), samples, ARGS, DEV)
for _ in range(3):
    opt.zero_grad()
    for batch in T.microbatches(list(range(len(samples))), samples, ARGS.token_budget):
        T.accumulate_gradients(model, batch, samples, before_lp, ARGS, DEV)
    for p in params:
        p.grad.div_(denom)
    opt.step()
after_lp = T.old_logprobs(model, all_batches(), samples, ARGS, DEV)
gain = sum(s["adv"] * float((after_lp[i] - before_lp[i]).sum()) for i, s in enumerate(samples))
up = sum(float((after_lp[i] - before_lp[i]).sum()) for i, s in enumerate(samples) if s["adv"] > 0)
down = sum(float((after_lp[i] - before_lp[i]).sum()) for i, s in enumerate(samples) if s["adv"] < 0)
check("updates raise log-prob of rewarded answers and lower the others", gain > 0 and up > 0 and down < 0,
      f"rewarded {up:+.3f}, unrewarded {down:+.3f}")

# ---- 6. answers cut at the context limit left out of the step (--overlong exclude)
def write_groups(path_, groups_):
    with open(path_, "w") as f_:
        for g_ in groups_:
            f_.write(json.dumps(g_) + "\n")


def roll(ids, reward, finish):
    return {"ids": ids, "reward": reward, "finish": finish}


cut_groups = [
    # mixed among the finished answers, two cut answers
    {"problem_id": "a", "prompt_ids": [5, 6], "rollouts": [
        roll([7, 8, 2], 1, "stop"), roll([9, 10, 11], 0, "length"), roll([12, 2], 0, "stop"),
        roll([13, 14, 15, 2], 0, "stop"), roll([16, 17], 0, "length")]},
    # every finished answer right: informative only if cut answers count as wrong
    {"problem_id": "b", "prompt_ids": [5], "rollouts": [
        roll([7, 2], 1, "stop"), roll([8, 9, 10], 0, "length"), roll([11, 12, 2], 1, "stop")]},
    # nothing cut
    {"problem_id": "c", "prompt_ids": [5, 6, 7], "rollouts": [
        roll([8, 2], 1, "stop"), roll([9, 10, 2], 1, "stop"), roll([11, 2], 0, "stop")]},
    # every finished answer wrong
    {"problem_id": "d", "prompt_ids": [5], "rollouts": [roll([7, 2], 0, "stop"), roll([8, 9], 0, "length")]},
    # one finished answer only
    {"problem_id": "e", "prompt_ids": [5], "rollouts": [roll([7, 2], 1, "stop"), roll([18, 19], 0, "length")]},
]
cut_path = os.path.join(tmp, "cut_groups.jsonl")
write_groups(cut_path, cut_groups)
kept = T.load_groups(cut_path, ARGS.max_len, ARGS.eos_id, overlong="exclude")
as_wrong = T.load_groups(cut_path, ARGS.max_len, ARGS.eos_id, overlong="wrong")
cut_seqs = {tuple(g["prompt_ids"] + r["ids"]) for g in cut_groups for r in g["rollouts"] if r["finish"] != "stop"}
check("exclude: no cut answer is trained on; counted as wrong, all of them are",
      not any(tuple(x["seq"]) in cut_seqs for x in kept)
      and sum(tuple(x["seq"]) in cut_seqs for x in as_wrong) == len(cut_seqs) and len(as_wrong) == 15)
check("exclude: only groups with right and wrong finished answers remain",
      sorted({x["group"] for x in kept}) == [0, 2] and len(kept) == 6, f"{len(kept)} rollouts of groups {sorted({x['group'] for x in kept})}")
want_a = T.group_advantages([1.0, 0.0, 0.0])
want_c = T.group_advantages([1.0, 1.0, 0.0])
got_a = [x["adv"] for x in kept if x["group"] == 0]
got_c = [x["adv"] for x in kept if x["group"] == 2]
check("exclude: advantages are those of the finished answers alone",
      got_a == want_a and got_c == want_c and abs(sum(got_a)) < 1e-6
      and [x["adv"] for x in as_wrong if x["group"] == 0] == T.group_advantages([1.0, 0.0, 0.0, 0.0, 0.0]),
      f"group a: {[round(v, 3) for v in got_a]} (with cut answers as wrong: "
      f"{[round(x['adv'], 3) for x in as_wrong if x['group'] == 0]})")
# The same file with the cut answers and the uniform groups deleted by hand must give the same step.
by_hand = [{**g, "rollouts": [r for r in g["rollouts"] if r["finish"] == "stop"]} for g in cut_groups]
by_hand = [g for g in by_hand if len({r["reward"] for r in g["rollouts"]}) == 2]
hand_path = os.path.join(tmp, "cut_groups_by_hand.jsonl")
write_groups(hand_path, by_hand)
ref = T.load_groups(hand_path, ARGS.max_len, ARGS.eos_id, overlong="wrong")
same_data = [(x["seq"], x["n_prompt"], x["adv"]) for x in kept] == [(x["seq"], x["n_prompt"], x["adv"]) for x in ref]


def step_gradient(samples_):
    for q in params:
        q.grad = None
    batches_ = T.microbatches(list(range(len(samples_))), samples_, ARGS.nograd_token_budget)
    old_ = T.old_logprobs(model, batches_, samples_, ARGS, DEV)
    total_ = None
    for b_ in batches_:
        part_ = T.accumulate_gradients(model, b_, samples_, old_, ARGS, DEV)
        total_ = part_ if total_ is None else T.add_stats(total_, part_)
    return [q.grad.clone() for q in params], total_


g_kept, st_kept = step_gradient(kept)
g_ref, st_ref = step_gradient(ref)
g_wrong, st_wrong = step_gradient(as_wrong)
check("exclude equals training on a file from which the cut answers were deleted by hand (data, loss, gradient)",
      same_data and torch.equal(st_kept, st_ref) and all(torch.equal(a, b) for a, b in zip(g_kept, g_ref))
      and any(not torch.equal(a, b) for a, b in zip(g_kept, g_wrong)),
      f"{len(kept)} rollouts; counted as wrong the gradient differs")
check("load_groups without the option still counts cut answers as wrong",
      [(x["seq"], x["adv"]) for x in T.load_groups(cut_path, ARGS.max_len, ARGS.eos_id)] == [(x["seq"], x["adv"]) for x in as_wrong])

# ---- 7. cut answers count as wrong in the group statistics but carry no gradient (--overlong baseline)
base = T.load_groups(cut_path, ARGS.max_len, ARGS.eos_id, overlong="baseline")
check("baseline: no cut answer is trained on; groups a, b, c, e remain (d has no right answer)",
      not any(tuple(x["seq"]) in cut_seqs for x in base)
      and sorted({x["group"] for x in base}) == [0, 1, 2, 4] and len(base) == 9,
      f"{len(base)} rollouts of groups {sorted({x['group'] for x in base})}")
adv_a = T.group_advantages([1.0, 0.0, 0.0, 0.0, 0.0])
adv_b = T.group_advantages([1.0, 0.0, 1.0])
adv_e = T.group_advantages([1.0, 0.0])
check("baseline: the finished answers get the advantages of the whole group with cut answers as wrong",
      [x["adv"] for x in base if x["group"] == 0] == [adv_a[0], adv_a[2], adv_a[3]]
      and [x["adv"] for x in base if x["group"] == 1] == [adv_b[0], adv_b[2]] and adv_b[0] > 0
      and [x["adv"] for x in base if x["group"] == 2] == want_c
      and [x["adv"] for x in base if x["group"] == 4] == [adv_e[0]] and abs(adv_e[0] - 1.0) < 1e-5,
      f"group a: {[round(x['adv'], 3) for x in base if x['group'] == 0]}, "
      f"group b: {[round(x['adv'], 3) for x in base if x['group'] == 1]}, "
      f"group e: {[round(x['adv'], 3) for x in base if x['group'] == 4]}")
# It must equal the "wrong" step with the cut answers (and the group without a right answer) removed.
wrong_fin = [x for x in as_wrong if tuple(x["seq"]) not in cut_seqs and x["group"] != 3]
same_base = ([(x["group"], x["seq"], x["n_prompt"], x["adv"]) for x in base]
             == [(x["group"], x["seq"], x["n_prompt"], x["adv"]) for x in wrong_fin])
g_base, st_base = step_gradient(base)
g_fin, st_fin = step_gradient(wrong_fin)
check("baseline equals the cut-as-wrong step with the cut answers taken out (data, loss, gradient); it differs from both other rules",
      same_base and torch.equal(st_base, st_fin) and all(torch.equal(a, b) for a, b in zip(g_base, g_fin))
      and any(not torch.equal(a, b) for a, b in zip(g_base, g_kept))
      and any(not torch.equal(a, b) for a, b in zip(g_base, g_wrong)),
      f"{len(base)} rollouts")
check("the earlier rules give the same samples as before",
      [(x["seq"], x["adv"]) for x in T.load_groups(cut_path, ARGS.max_len, ARGS.eos_id, overlong="exclude")]
      == [(x["seq"], x["adv"]) for x in kept]
      and [(x["seq"], x["adv"]) for x in T.load_groups(cut_path, ARGS.max_len, ARGS.eos_id, overlong="wrong")]
      == [(x["seq"], x["adv"]) for x in as_wrong])

print(f"\n{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
