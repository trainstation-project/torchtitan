"""GRPO policy trainer: one process per GPU, stays resident between rollout phases.

    python -m torch.distributed.run --nproc_per_node=8 trainer.py --run-dir <dir> --init <fp32 HF dir> ...

Loop per rollout step N (policy-N are the weights after N steps):
  wait for <run>/rollouts/step-N/GO           (the driver writes it once the generation server is gone)
  read  <run>/rollouts/step-N/train_groups.jsonl
  old log-probs of every response token under policy-N (no grad, in the microbatches of the updates)
  M minibatch updates with the clipped surrogate loss
  write policy-(N+1) in bf16 to <shm>/policy-(N+1)/ for the next rollouts, then TRAIN_DONE
A <run>/FINISH file instead of GO ends the run: the state is saved first.
Every --save-every steps the fp32 weights and optimizer state go to <run>/state/step-N (resume point);
at multiples of --eval-every a bf16 copy also goes to <run>/hf/step-N and the trainer exits so that the
evaluation can use all GPU memory; the driver starts it again afterwards.

The loss is the one of torchtitan/experiments/rl/losses/dapo.py (per-token clipped surrogate, sum over
response tokens divided by the number of response tokens of the minibatch) plus the dual clip of the
DAPO reference implementation (verl compute_policy_loss, clip_ratio_c=10 in the DAPO recipe), which
dapo.py does not have. The advantage is the one of rollout/advantage.py with std normalization
(standard GRPO). With --overlong exclude an answer that hit the context limit is not part of the step:
it is in no loss term and in no group statistic (the overlong filtering of the DAPO paper).

All ranks hold a full fp32 replica; gradients are summed with all_reduce, so the replicas stay identical.
"""
import argparse
import gc
import json
import math
import os
import random
import shutil
import statistics
import sys
import time

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

MAX_LOG_RATIO = 10.0
ASSET_FILES = (
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def log(msg):
    if RANK == 0:
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


# ---------------------------------------------------------------- data


def load_groups(path, max_len, eos_id, overlong="wrong"):
    """Rollout samples of the informative groups, with group-relative advantages.

    overlong="wrong": an answer cut at the context limit is a wrong answer like any other.
    overlong="exclude": such an answer is left out altogether. The advantages are those of the group's
    finished answers alone, and a group whose finished answers are all right or all wrong has no
    gradient and is skipped.
    overlong="baseline": such an answer is a wrong answer in the group's mean and std, so the finished
    answers get the advantages of overlong="wrong", but it is not a training sample (no gradient
    through its tokens). A group whose answers all have the same reward is skipped.
    """
    samples = []
    with open(path) as f:
        for gi, line in enumerate(f):
            g = json.loads(line)
            rollouts = g["rollouts"]
            if overlong == "exclude":
                rollouts = [r for r in rollouts if r["finish"] == "stop"]
                if len({float(r["reward"]) for r in rollouts}) < 2:
                    continue
            if overlong == "baseline" and len({float(r["reward"]) for r in rollouts}) < 2:
                continue
            advantages = group_advantages([float(r["reward"]) for r in rollouts])
            for r, adv in zip(rollouts, advantages):
                if overlong == "baseline" and r["finish"] != "stop":
                    continue
                ids = list(r["ids"])
                if r["finish"] == "stop" and (not ids or ids[-1] != eos_id):
                    ids.append(eos_id)  # the decision to stop is part of the policy
                seq = (g["prompt_ids"] + ids)[:max_len]
                n_prompt = len(g["prompt_ids"])
                if len(seq) <= n_prompt:
                    continue
                samples.append(
                    {
                        "group": gi,
                        "seq": seq,
                        "n_prompt": n_prompt,
                        "adv": adv,
                    }
                )
    return samples


def plan_minibatches(samples, mb_prompts, world, seed):
    """[minibatch][rank] -> sample indices. Whole groups per minibatch, tokens balanced over ranks."""
    groups = sorted({s["group"] for s in samples})
    random.Random(seed).shuffle(groups)
    n_mb = max(1, round(len(groups) / mb_prompts))
    plan = []
    for m in range(n_mb):
        gs = set(groups[m::n_mb])
        idx = sorted((i for i, s in enumerate(samples) if s["group"] in gs), key=lambda i: -len(samples[i]["seq"]))
        load = [0] * world
        per_rank = [[] for _ in range(world)]
        for i in idx:
            r = min(range(world), key=lambda j: load[j])
            per_rank[r].append(i)
            load[r] += len(samples[i]["seq"])
        plan.append(per_rank)
    return plan


def microbatches(indices, samples, budget, max_pairs=0):
    """Consecutive runs of the length-sorted samples whose padded size fits the token budget.

    With max_pairs > 0 the batch also keeps sequences * longest^2 within it: the backward pass of the
    CK attention library holds one value per head and (query, key) pair.
    """
    out, cur = [], []
    for i in sorted(indices, key=lambda i: -len(samples[i]["seq"])):
        longest = len(samples[cur[0]]["seq"]) if cur else len(samples[i]["seq"])
        if cur and ((len(cur) + 1) * longest > budget or (max_pairs and (len(cur) + 1) * longest * longest > max_pairs)):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------- model


def policy_from_pretrained(src, args, device):
    """Use the same attention implementation for policy scoring and gradient recomputation."""
    from transformers import AutoModelForCausalLM

    kwargs = {}
    if args.fa_library == "flash2":
        if device.type != "cuda":
            raise ValueError("flash2 requires a GPU (ROCm or CUDA)")
        if min(args.token_budget, args.nograd_token_budget) < args.max_len:
            raise ValueError("flash2 requires both token budgets >= --max-len for a single full trajectory")
        if args.max_len > 32768 and args.no_grad_checkpoint:
            raise ValueError("long-context flash2 requires gradient checkpointing")
        # Use the external flash-attn package, bypassing PyTorch's ROCm SDPA selector.
        # GraniteAttention supplies its own scaling (1/64), RoPE, GQA and causal flag.
        # Keep fp32 parameters. hidden_of_response_tokens runs the trunk in bf16 autocast.
        from flash_attn import flash_attn_func  # noqa: F401  # fail before loading weights on ABI mismatch
        kwargs["attn_implementation"] = "flash_attention_2"
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, **kwargs)
    if args.fa_library == "flash2":
        if model.config._attn_implementation != "flash_attention_2":
            raise RuntimeError("refusing to fall back from flash_attention_2")
        if args.max_len > model.config.max_position_embeddings:
            raise ValueError("--max-len exceeds model context")
    return model


def hidden_of_response_tokens(model, batch, samples, pad_id, device):
    """Hidden states that predict the response tokens, and those tokens.

    Sequences are right-padded; with causal attention the padding cannot influence earlier positions,
    so no attention mask is needed.
    """
    longest = max(len(samples[i]["seq"]) for i in batch)
    ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
    rows, cols, counts = [], [], []
    for b, i in enumerate(batch):
        s = samples[i]
        n = len(s["seq"])
        ids[b, :n] = torch.tensor(s["seq"], dtype=torch.long)
        rows.append(torch.full((n - s["n_prompt"],), b, dtype=torch.long))
        cols.append(torch.arange(s["n_prompt"] - 1, n - 1, dtype=torch.long))
        counts.append(n - s["n_prompt"])
    ids = ids.to(device)
    rows = torch.cat(rows).to(device)
    cols = torch.cat(cols).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return hidden[rows, cols], ids[rows, cols + 1], counts


def clipped_surrogate(lp, old, adv, clip_low, clip_high, clip_c):
    """Per-token PPO loss with the dual clip of the DAPO reference (verl compute_policy_loss).

    With r = exp(lp - old): max(-A r, -A clip(r, 1 - low, 1 + high)), and for A < 0 at most -A c.
    Without the bound c a token with a negative advantage whose probability rose gets a gradient
    that grows with r; one token with r = 457 gave 90% of the gradient of a 5M-token update here.
    Returns the loss, r, clip(r) and the mask of the tokens held by the bound c.
    """
    ratio = torch.exp(torch.clamp(lp - old, -MAX_LOG_RATIO, MAX_LOG_RATIO))
    clipped = torch.clamp(ratio, 1 - clip_low, 1 + clip_high)
    loss = torch.max(-adv * ratio, -adv * clipped)
    bound = -adv * clip_c
    capped = (adv < 0) & (loss > bound)
    return torch.where(capped, bound, loss), ratio, clipped, capped


def group_advantages(rewards):
    """(r - mean) / (population std + 1e-6), the std-normalized GRPO advantage."""
    mean = sum(rewards) / len(rewards)
    denom = statistics.pstdev(rewards) + 1e-6
    return [(r - mean) / denom for r in rewards]


def head_logprobs(model, hidden, targets, want_entropy=False):
    """fp32 language-model head: log-prob of the targets (and entropy) for a chunk of positions."""
    logits = (hidden.float() @ model.lm_head.weight.float().t()) / model.config.logits_scaling
    logp = torch.log_softmax(logits, dim=-1)
    lp = logp.gather(1, targets[:, None]).squeeze(1)
    ent = None
    if want_entropy:
        with torch.no_grad():  # a metric only
            ent = -(logp.exp() * logp).sum(-1)
    return lp, ent


@torch.no_grad()
def old_logprobs(model, batches, samples, args, device):
    """Log-probs of the response tokens under the current weights, per sample (CPU tensors).

    batches: lists of sample indices, one forward pass each. Given the microbatches of the updates,
    the first update of a step repeats exactly these forward passes and sees ratio 1 on every token.
    """
    out = {}
    for batch in batches:
        hidden, targets, counts = hidden_of_response_tokens(model, batch, samples, args.pad_id, device)
        parts = []
        for a in range(0, hidden.shape[0], args.head_chunk):
            lp, _ = head_logprobs(model, hidden[a : a + args.head_chunk], targets[a : a + args.head_chunk])
            parts.append(lp)
        lp = torch.cat(parts).cpu()
        pos = 0
        for i, n in zip(batch, counts):
            out[i] = lp[pos : pos + n]
            pos += n
        del hidden, targets
    return out


def accumulate_gradients(model, batch, samples, old_lp, args, device):
    """Add the gradient of the *summed* token losses of one microbatch; return summed metrics."""
    hidden, targets, counts = hidden_of_response_tokens(model, batch, samples, args.pad_id, device)
    adv = torch.cat([torch.full((n,), samples[i]["adv"]) for i, n in zip(batch, counts)]).to(device)
    old = torch.cat([old_lp[i] for i in batch]).to(device)
    leaf = hidden.detach().float().requires_grad_(True)
    stats = torch.zeros(N_STATS, dtype=torch.float64, device=device)
    for a in range(0, leaf.shape[0], args.head_chunk):
        sl = slice(a, a + args.head_chunk)
        lp, ent = head_logprobs(model, leaf[sl], targets[sl], want_entropy=True)
        token_loss, ratio, clipped, capped = clipped_surrogate(
            lp, old[sl], adv[sl], args.clip_low, args.clip_high, args.clip_c)
        token_loss.sum().backward()  # into leaf.grad and lm_head.weight.grad
        with torch.no_grad():
            diff = lp - old[sl]
            # sums of: loss, ratio, tokens outside the clip range, log-ratio, entropy, log-prob, tokens,
            # tokens held by the bound c; the last entry is a maximum: the largest |log-ratio|
            add_stats(stats, torch.stack(
                [
                    token_loss.sum(),
                    ratio.sum(),
                    ((ratio - clipped).abs() > 1e-6).float().sum(),
                    diff.sum(),
                    ent.sum(),
                    lp.sum(),
                    torch.tensor(float(lp.numel()), device=device),
                    capped.float().sum(),
                    diff.abs().max(),
                ]
            ).double())
        del lp, ent, ratio, clipped, capped, token_loss, diff
    hidden.backward(leaf.grad.to(hidden.dtype))  # through the trunk
    return stats


N_STATS = 9


def add_stats(total, part):
    """Add the sums of one part of the tokens; the last entry is a maximum."""
    peak = torch.maximum(total[-1], part[-1])
    total += part
    total[-1] = peak
    return total


def block_norms(params, block_of, n_blocks):
    """Gradient norm per parameter block (one value for the embedding, each layer, the head, ...)."""
    sq = torch.stack([q.grad.float().pow(2).sum() if q.grad is not None else q.new_zeros(()) for q in params])
    return torch.zeros(n_blocks, device=sq.device, dtype=sq.dtype).index_add_(0, block_of, sq).sqrt()


def norms_agree(a, b, tol_block, tol_total):
    """Two computations of one gradient: every block norm within tol_block, the total within tol_total.

    Blocks that carry less than 1e-3 of the total norm are compared through the total only.
    """
    ta, tb = float(a.norm()), float(b.norm())
    if not (math.isfinite(ta) and math.isfinite(tb)):
        return False
    if abs(ta - tb) > tol_total * max(ta, tb, 1e-30):
        return False
    big = torch.maximum(a, b) > 1e-3 * max(ta, tb)
    return bool(((a - b).abs()[big] <= tol_block * torch.maximum(a, b)[big]).all())


def verified_gradients(model, batch, samples, old_lp, args, device, params, block_of, n_blocks):
    """Gradient of one microbatch, computed until two computations agree; it is left in .grad.

    For --verify. The default attention library of this ROCm build (AOTriton) returns results that
    change from call to call; a wrong result does not repeat, so two computations that agree are taken
    as right. With the CK library a whole step computed this way (2016 rollouts, 37.9M tokens) had no
    disagreement, so the trainer runs without it by default.
    Returns (stats of the accepted computation or None if none agreed, number of computations).
    """
    seen = []
    for attempt in range(1, args.max_attempts + 1):
        for q in params:
            q.grad = None
        stats = accumulate_gradients(model, batch, samples, old_lp, args, device)
        norms = block_norms(params, block_of, n_blocks)
        if any(norms_agree(norms, prev, args.agree_block, args.agree_total) for prev in seen):
            return stats, attempt
        seen.append(norms)
    for q in params:
        q.grad = None
    return None, args.max_attempts


def verified_old_logprobs(model, batches, samples, args, device):
    """old_logprobs computed twice; a batch with a sequence whose results differ is computed again
    until two computations of it agree. Returns the log-probs and the number of batches recomputed."""
    history = [[old_logprobs(model, [b], samples, args, device) for _ in range(2)] for b in batches]
    out, redone = {}, 0
    for b, h in zip(batches, history):
        while True:
            ok = [y for x in range(len(h)) for y in range(x + 1, len(h))
                  if all(float((h[x][i] - h[y][i]).abs().max()) <= args.agree_logprob for i in b)]
            if ok:
                out.update(h[ok[0]])
                break
            if len(h) >= args.max_attempts + 2:
                raise RuntimeError(f"old log-probs of a batch never agreed in {len(h)} computations")
            h.append(old_logprobs(model, [b], samples, args, device))
            redone += 1
    return out, redone


def allocate_optimizer_state(optimizer, params):
    """Create the Adam moments now instead of at the first update.

    AdamW allocates them in its first step(). By then the allocator caches the blocks of the first
    backward passes, among them one of 80 GiB (CK attention of a 32K sequence); a moment tensor placed
    inside such a block keeps all of it reserved for the rest of the run, and the rollout server does
    not get its memory. A step with zero gradients and lr 0 changes no weight and leaves zero moments;
    the step counters are set back, so the state equals that of a new optimizer.
    """
    if optimizer.state:
        return
    lrs = [g["lr"] for g in optimizer.param_groups]
    for g in optimizer.param_groups:
        g["lr"] = 0.0
    for q in params:
        q.grad = torch.zeros_like(q)
    optimizer.step()
    for g, lr in zip(optimizer.param_groups, lrs):
        g["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    for state in optimizer.state.values():
        state["step"].zero_()
        if float(state["exp_avg"].abs().max()) != 0.0 or float(state["exp_avg_sq"].abs().max()) != 0.0:
            raise RuntimeError("optimizer state is not zero after the allocation step")


class ServedWeights:
    """Inside the block the model holds exactly the weights the rollout server had: the bf16 rounding of
    the fp32 master weights. The master weights come back bit-identical afterwards."""

    def __init__(self, params):
        self.params = params

    def __enter__(self):
        self.backup = [q.data.clone() for q in self.params]
        for q in self.params:
            q.data.copy_(q.data.to(torch.bfloat16).to(torch.float32))

    def __exit__(self, *exc):
        for q, b in zip(self.params, self.backup):
            q.data.copy_(b)
        del self.backup


@torch.no_grad()
def generator_check(model, path, args, device):
    """Log-probs the server reported for its own samples against ours for the same tokens.

    A large gap would mean that trainer and server do not see the same sequence (template, BOS/EOS,
    positions) or the same model."""
    samples, gen = [], []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if len(samples) >= args.check_rollouts:
                break
            ids = list(r["ids"])
            if not ids or not r.get("gen_logprobs"):
                continue
            samples.append({"seq": (r["prompt_ids"] + ids)[: args.max_len], "n_prompt": len(r["prompt_ids"])})
            gen.append(torch.tensor(r["gen_logprobs"], dtype=torch.float32))
    if not samples:
        return {}
    ours = old_logprobs(model, microbatches(list(range(len(samples))), samples, args.nograd_token_budget),
                        samples, args, device)
    diffs, mismatched = [], 0
    for i, g in enumerate(gen):
        n = min(len(g), len(ours[i]))
        mismatched += len(g) != len(ours[i])
        diffs.append(ours[i][:n] - g[:n])
    d = torch.cat(diffs)
    return {
        "check/gen_vs_trainer_logprob_absdiff_mean": float(d.abs().mean()),
        "check/gen_vs_trainer_logprob_diff_mean": float(d.mean()),
        "check/gen_vs_trainer_logprob_absdiff_p99": float(d.abs().kthvalue(max(1, int(0.99 * d.numel()))).values),
        "check/tokens": d.numel(),
        "check/rollouts_with_length_mismatch": mismatched,
    }


# ---------------------------------------------------------------- checkpoints


def write_hf(model, out_dir, assets, dtype):
    """Model folder that vLLM / transformers can load. Written to a temp dir and renamed."""
    tmp = out_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    state = {k: v.detach().to("cpu", dtype).contiguous() for k, v in model.state_dict().items()}
    save_file(state, os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(assets, "config.json")) as f:
        config = json.load(f)
    config["tie_word_embeddings"] = False
    config["torch_dtype"] = "bfloat16" if dtype == torch.bfloat16 else "float32"
    with open(os.path.join(tmp, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for name in ASSET_FILES:
        shutil.copyfile(os.path.join(assets, name), os.path.join(tmp, name))
    shutil.rmtree(out_dir, ignore_errors=True)
    os.rename(tmp, out_dir)


def latest_state(run_dir):
    path = os.path.join(run_dir, "state", "LATEST")
    return int(open(path).read().strip()) if os.path.exists(path) else None


def save_state(model, optimizer, run_dir, step, assets, keep):
    d = os.path.join(run_dir, "state", f"step-{step}")
    write_hf(model, d, assets, torch.float32)
    torch.save(optimizer.state_dict(), os.path.join(d, "optimizer.pt"))
    with open(os.path.join(run_dir, "state", "LATEST.tmp"), "w") as f:
        f.write(str(step))
    os.replace(os.path.join(run_dir, "state", "LATEST.tmp"), os.path.join(run_dir, "state", "LATEST"))
    steps = sorted(
        int(n.split("-")[1]) for n in os.listdir(os.path.join(run_dir, "state")) if n.startswith("step-") and "." not in n
    )
    for s in steps[:-keep]:
        shutil.rmtree(os.path.join(run_dir, "state", f"step-{s}"), ignore_errors=True)


# ---------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--shm-dir", required=True)
    p.add_argument("--init", required=True, help="fp32 HF folder of the starting policy")
    p.add_argument("--assets", required=True, help="HF folder with config, tokenizer and chat template")
    p.add_argument("--total-steps", type=int, required=True)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--keep-states", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.98)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--clip-low", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--clip-c", type=float, default=10.0,
                   help="dual clip: ratio above which a token with negative advantage gets no gradient (DAPO: 10)")
    p.add_argument("--mb-prompts", type=int, default=16, help="prompt groups per optimizer update")
    p.add_argument("--overlong", choices=("wrong", "exclude", "baseline"), default="wrong",
                   help="answers cut at the context limit: a wrong answer, left out of loss and group "
                        "statistics, or a wrong answer in the group statistics without a gradient")
    p.add_argument("--max-len", type=int, default=32768)
    p.add_argument("--token-budget", type=int, default=98304, help="padded tokens per microbatch with grad")
    p.add_argument("--nograd-token-budget", type=int, default=262144)
    p.add_argument("--attn-mem-gib", type=float, default=85.0,
                   help="memory for the attention matrices of one microbatch with grad (CK library): "
                        "sequences * longest^2 * heads * 2 bytes; one 32,768-token sequence needs 80 GiB")
    p.add_argument("--head-chunk", type=int, default=4096)
    p.add_argument("--pad-id", type=int, default=100256)
    p.add_argument("--eos-id", type=int, default=100257)
    p.add_argument("--check-rollouts", type=int, default=8, help="rollouts per step for the generator check")
    p.add_argument("--wandb-project", default="")
    p.add_argument("--run-name", default="")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--verify", action="store_true",
                   help="compute every gradient and old log-prob twice and accept only agreeing results")
    p.add_argument("--max-attempts", type=int, default=5, help="computations of one microbatch before it is skipped")
    p.add_argument("--agree-block", type=float, default=0.10, help="relative tolerance of a block's gradient norm")
    p.add_argument("--agree-total", type=float, default=0.03, help="relative tolerance of the whole gradient norm")
    p.add_argument("--agree-logprob", type=float, default=1e-3, help="absolute tolerance of a token log-prob")
    p.add_argument("--freeze-blocks", type=int, default=0,
                   help="freeze the token embedding and the first N transformer blocks (0 trains everything)")
    p.add_argument("--fa-library", default="ck", choices=("ck", "aotriton", "flash2"),
                   help="ROCm SDPA backend (ck/aotriton) or external flash-attn (flash2)")
    p.add_argument("--one-step", action="store_true", help="exit after one step (tests)")
    args = p.parse_args()

    global RANK
    RANK = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    use_cuda = torch.cuda.is_available() and not os.environ.get("GRPO_FORCE_CPU")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if use_cuda else torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    if use_cuda:
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if use_cuda and args.fa_library != "flash2" and hasattr(torch.backends.cuda, "preferred_rocm_fa_library"):
        # The default library of this ROCm build (AOTriton) is wrong for bf16 causal attention on long
        # sequences: results change from call to call, and block 0 of Granite (attention logits up to
        # +-1400) gets gradients that are 1e3..1e6 times too large or inf. CK is deterministic in the
        # forward pass and agrees with fp32. Measured with rl/grpo/analysis/diag_pos.py.
        torch.backends.cuda.preferred_rocm_fa_library(args.fa_library)
        log(f"flash-attention library: {torch.backends.cuda.preferred_rocm_fa_library()}")

    step = latest_state(args.run_dir)
    src = args.init if step is None else os.path.join(args.run_dir, "state", f"step-{step}")
    step = step or 0
    log(f"rank {RANK}/{world} loading {src} (step {step}) on {device}")
    model = policy_from_pretrained(src, args, device)
    log(f"attention={model.config._attn_implementation} max_len={args.max_len} "
        f"token_budget={args.token_budget} nograd_token_budget={args.nograd_token_budget}")
    model.to(device)
    model.train()
    model.config.use_cache = False
    if not args.no_grad_checkpoint:
        # Without it one 32K-token rollout keeps about 200 GiB of activations for the backward pass.
        model.gradient_checkpointing_enable()
    if args.freeze_blocks > 0:
        model.model.embed_tokens.requires_grad_(False)
        for layer in model.model.layers[: args.freeze_blocks]:
            layer.requires_grad_(False)
    decay = [q for q in model.parameters() if q.requires_grad and q.ndim >= 2]
    no_decay = [q for q in model.parameters() if q.requires_grad and q.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        fused=use_cuda,
    )
    opt_path = os.path.join(src, "optimizer.pt")
    if os.path.exists(opt_path):
        optimizer.load_state_dict(torch.load(opt_path, map_location=device))
        log("optimizer state restored")
    params = [q for q in model.parameters() if q.requires_grad]
    before = sum(float(q.detach().double().sum()) for q in params)
    allocate_optimizer_state(optimizer, params)
    if sum(float(q.detach().double().sum()) for q in params) != before:
        raise RuntimeError("the allocation step of the optimizer changed the weights")
    names = {id(q): n for n, q in model.named_parameters()}
    block_names = []
    for q in params:
        n = names[id(q)]
        b = "layer" + n.split(".layers.")[1].split(".")[0] if ".layers." in n else n.rsplit(".", 1)[0]
        if b not in block_names:
            block_names.append(b)
    block_of = torch.tensor(
        [block_names.index("layer" + names[id(q)].split(".layers.")[1].split(".")[0] if ".layers." in names[id(q)]
                           else names[id(q)].rsplit(".", 1)[0]) for q in params], device=device)
    max_pairs = 0
    if use_cuda and args.fa_library == "ck":
        max_pairs = int(args.attn_mem_gib * 2**30 / (model.config.num_attention_heads * 2))
    all_params = list(model.parameters())  # the server holds every weight in bf16, frozen ones included
    # Gradient of the embedding and block 0, watched separately: a wrong attention kernel shows up there.
    first_params = [q for q in list(model.model.embed_tokens.parameters()) + list(model.model.layers[0].parameters())
                    if q.requires_grad]
    log(f"trainable {sum(q.numel() for q in params) / 1e9:.3f}B of {sum(q.numel() for q in all_params) / 1e9:.3f}B parameters")

    wb = None
    if RANK == 0 and args.wandb_project and os.environ.get("WANDB_API_KEY"):
        import wandb

        wb = wandb.init(entity=os.environ.get("WANDB_TEAM"), project=args.wandb_project, group=args.run_name,
                        id=args.run_name, name=args.run_name, job_type="train", resume="allow",
                        config=vars(args), settings=wandb.Settings(silent=True))
        wandb.define_metric("*", step_metric="rl_step")
        # Validation results of this run go into the same wandb run, at rl_step = steps trained.
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import eval_wandb

            eval_wandb.log_pending(wb, args.run_dir, log)
        except Exception as e:  # logging must never stop the training
            log(f"validation results not logged to wandb: {e!r}")

    def publish_policy(n):
        if RANK == 0:
            d = os.path.join(args.shm_dir, f"policy-{n}")
            if not os.path.exists(os.path.join(d, "READY")):
                write_hf(model, d, args.assets, torch.bfloat16)
                open(os.path.join(d, "READY"), "w").close()
            for name in os.listdir(args.shm_dir):
                if name.startswith("policy-") and name != f"policy-{n}":
                    shutil.rmtree(os.path.join(args.shm_dir, name), ignore_errors=True)
        if use_cuda:
            gc.collect()  # the checkpointing frames of the last backward pass sit in reference cycles
            torch.cuda.empty_cache()

    os.makedirs(args.shm_dir, exist_ok=True)
    publish_policy(step)
    log(f"policy-{step} ready")

    saved_step = step
    while step < args.total_steps:
        rdir = os.path.join(args.run_dir, "rollouts", f"step-{step}")
        # The driver writes GO for this step, or FINISH to end the run here. Never both, and only
        # while every rank sits in this loop, so all ranks take the same branch.
        while not os.path.exists(os.path.join(rdir, "GO")):
            if os.path.exists(os.path.join(args.run_dir, "FINISH")):
                if RANK == 0 and step > saved_step:
                    save_state(model, optimizer, args.run_dir, step, args.assets, args.keep_states)
                    log(f"FINISH: state saved at step {step}")
                if wb is not None:
                    wb.finish()
                log("FINISH file found, trainer exit")
                return
            time.sleep(2)
        t0 = time.time()
        samples = load_groups(os.path.join(rdir, "train_groups.jsonl"), args.max_len, args.eos_id, args.overlong)
        if not samples:
            raise RuntimeError(f"step {step}: no rollout to train on in {rdir}/train_groups.jsonl")
        plan = plan_minibatches(samples, args.mb_prompts, world, seed=step)
        n_resp = sum(len(s["seq"]) - s["n_prompt"] for s in samples)
        log(f"step {step}: {len({s['group'] for s in samples})} groups, {len(samples)} rollouts, "
            f"{n_resp / 1e6:.2f}M response tokens, {len(plan)} updates")

        check = {}
        check_path = os.path.join(rdir, "check_rollouts.jsonl")
        if RANK == 0 and os.path.exists(check_path):
            with ServedWeights(all_params):  # the server's own log-probs against ours, with its weights
                check = generator_check(model, check_path, args, device)
            log(f"step {step} generator check: " + json.dumps({k: round(v, 5) for k, v in check.items()}))
        # Old log-probs: the weights at the start of the step, in the microbatches of the updates, as in
        # the reference implementation. The first update repeats these forward passes exactly, so its
        # ratio is 1 on every token; a larger |log-ratio| there means a forward pass that does not repeat.
        # (Taken with the bf16-rounded weights or in other batches, 0.02% of the tokens leave the clip
        # range before any update, a few of them with ratios in the hundreds.)
        batches = [b for per_rank in plan for b in microbatches(per_rank[RANK], samples, args.token_budget, max_pairs)]
        if args.verify:
            old_lp, old_redone = verified_old_logprobs(model, batches, samples, args, device)
        else:
            old_lp, old_redone = old_logprobs(model, batches, samples, args, device), 0
        del batches
        old_redone = torch.tensor([float(old_redone)], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(old_redone)
        t1 = time.time()

        history = []
        for m, per_rank in enumerate(plan):
            denom = sum(len(samples[i]["seq"]) - samples[i]["n_prompt"] for r in per_rank for i in r)
            optimizer.zero_grad(set_to_none=True)
            stats = torch.zeros(N_STATS, dtype=torch.float64, device=device)
            # computations beyond two per microbatch, microbatches skipped, tokens skipped
            redo = torch.zeros(3, dtype=torch.float64, device=device)
            if not args.verify:
                for batch in microbatches(per_rank[RANK], samples, args.token_budget, max_pairs):
                    add_stats(stats, accumulate_gradients(model, batch, samples, old_lp, args, device))
                total = [q.grad if q.grad is not None else torch.zeros_like(q) for q in params]
            else:
                total = [torch.zeros_like(q) for q in params]
                for batch in microbatches(per_rank[RANK], samples, args.token_budget, max_pairs):
                    got, attempts = verified_gradients(model, batch, samples, old_lp, args, device,
                                                       params, block_of, len(block_names))
                    redo[0] += attempts - 2
                    if got is None:
                        redo[1] += 1
                        redo[2] += sum(len(samples[i]["seq"]) - samples[i]["n_prompt"] for i in batch)
                        continue
                    add_stats(stats, got)
                    for acc, q in zip(total, params):
                        if q.grad is not None:
                            acc.add_(q.grad)
                            q.grad = None
            for acc, q in zip(total, params):
                if world > 1:
                    dist.all_reduce(acc)
                q.grad = acc.div_(denom)
            del total
            if world > 1:
                peak = stats[-1:].clone()
                dist.all_reduce(stats)
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                stats[-1] = peak[0]
                dist.all_reduce(redo)
            first_norm = float(torch.stack([q.grad.double().pow(2).sum() for q in first_params]).sum().sqrt()) if first_params else 0.0
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"non-finite gradient norm at step {step} update {m}")
            if args.fa_library == "flash2" and m == 0 and stats[-1].item() != 0.0:
                raise RuntimeError(f"flash2 old/current log-probs differ before first update: {stats[-1].item()}")
            optimizer.step()
            s = stats.tolist()
            history.append(
                {
                    "loss": s[0] / denom,
                    "ratio_mean": s[1] / denom,
                    "clip_frac": s[2] / denom,
                    "logprob_diff_mean": s[3] / denom,
                    "entropy": s[4] / denom,
                    "logprob_mean": s[5] / denom,
                    "capped_tokens": s[7],
                    "max_abs_log_ratio": s[8],
                    "grad_norm": float(grad_norm),
                    "grad_norm_first_block": first_norm,
                    "recomputed": redo[0].item(),
                    "skipped_microbatches": redo[1].item(),
                    "skipped_tokens": redo[2].item(),
                    "tokens": denom,
                }
            )
            log(f"step {step} update {m + 1}/{len(plan)}: loss {history[-1]['loss']:+.5f} "
                f"ratio {history[-1]['ratio_mean']:.4f} clip {history[-1]['clip_frac']:.4f} "
                f"kl {-history[-1]['logprob_diff_mean']:.5f} ent {history[-1]['entropy']:.4f} "
                f"gnorm {history[-1]['grad_norm']:.3f} (embedding+block0 {first_norm:.3f}) tokens {denom / 1e6:.2f}M "
                f"max|log r| {s[8]:.3f} capped {int(s[7])}"
                + (f" recomputed {int(redo[0].item())} skipped {int(redo[1].item())}" if args.verify else ""))
            if m == 0 and s[8] > 1e-3:
                log(f"WARNING step {step}: the first update saw |log-ratio| up to {s[8]:.4f}; its forward passes "
                    "should repeat those of the old log-probs exactly")
        optimizer.zero_grad(set_to_none=True)
        del old_lp
        t2 = time.time()

        step += 1
        publish_policy(step)
        mem = {}
        if use_cuda:
            mem = {"mem/peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "mem/rest_reserved_gib": torch.cuda.memory_reserved() / 2**30,
                   "mem/rest_allocated_gib": torch.cuda.memory_allocated() / 2**30}
            torch.cuda.reset_peak_memory_stats()
            if mem["mem/rest_reserved_gib"] > mem["mem/rest_allocated_gib"] + 16:
                log(f"WARNING rank {RANK}: {mem['mem/rest_reserved_gib']:.0f} GiB reserved at rest for "
                    f"{mem['mem/rest_allocated_gib']:.0f} GiB of tensors; a cached block is pinned by a live tensor")
        is_eval = step % args.eval_every == 0 or step >= args.total_steps
        if RANK == 0:
            if is_eval:
                write_hf(model, os.path.join(args.run_dir, "hf", f"step-{step}"), args.assets, torch.bfloat16)
            if is_eval or step % args.save_every == 0:
                save_state(model, optimizer, args.run_dir, step, args.assets, args.keep_states)
                saved_step = step
            t3 = time.time()
            metrics = {
                "rl_step": step - 1,
                "train/loss": sum(h["loss"] for h in history) / len(history),
                "train/loss_first_update": history[0]["loss"],
                "train/ratio_mean_last_update": history[-1]["ratio_mean"],
                "train/clip_frac_last_update": history[-1]["clip_frac"],
                "train/approx_kl_last_update": -history[-1]["logprob_diff_mean"],
                "train/entropy": history[0]["entropy"],
                "train/logprob_mean": history[0]["logprob_mean"],
                "train/grad_norm": sum(h["grad_norm"] for h in history) / len(history),
                "train/grad_norm_max": max(h["grad_norm"] for h in history),
                "train/grad_norm_first_block_max": max(h["grad_norm_first_block"] for h in history),
                "train/max_abs_log_ratio": max(h["max_abs_log_ratio"] for h in history),
                "train/tokens_capped_by_clip_c": sum(h["capped_tokens"] for h in history),
                "check/first_update_max_abs_log_ratio": history[0]["max_abs_log_ratio"],
                "check/verified": float(args.verify),
                "check/microbatches_recomputed": sum(h["recomputed"] for h in history),
                "check/microbatches_skipped": sum(h["skipped_microbatches"] for h in history),
                "check/tokens_skipped": sum(h["skipped_tokens"] for h in history),
                "check/old_logprob_sequences_recomputed": old_redone.item(),
                "train/updates": len(history),
                "train/response_tokens": n_resp,
                "train/rollouts": len(samples),
                "train/groups": len({s["group"] for s in samples}),
                "train/cut_answers_excluded": float(args.overlong == "exclude"),
                "train/cut_answers_without_gradient": float(args.overlong != "wrong"),
                "time/old_logprobs_s": t1 - t0,
                "time/updates_s": t2 - t1,
                "time/save_s": t3 - t2,
                "train/tokens_per_s": n_resp / max(t2 - t1, 1e-9),
            }
            metrics.update(check)
            metrics.update(mem)
            meta_path = os.path.join(rdir, "meta.json")
            if os.path.exists(meta_path):
                meta = json.load(open(meta_path))
                metrics.update({f"rollout/{k}": v for k, v in meta.get("wandb", {}).items()})
            with open(os.path.join(rdir, "train_metrics.json"), "w") as f:
                json.dump({"metrics": metrics, "updates": history}, f, indent=1)
            if wb is not None:
                wb.log(metrics)
            open(os.path.join(rdir, "TRAIN_DONE"), "w").close()
            log(f"step {step} done: old-logprobs {t1 - t0:.0f}s, updates {t2 - t1:.0f}s, save {t3 - t2:.0f}s, "
                + ", ".join(f"{k} {v:.0f}" for k, v in mem.items()))
        if world > 1:
            dist.barrier()
        if args.one_step or (is_eval and step < args.total_steps):
            break
    if wb is not None:
        wb.finish()
    log("trainer exit")


RANK = 0
if __name__ == "__main__":
    main()
