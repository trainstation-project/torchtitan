"""Bounded single-GPU probe. Compare full causal GQA to explicit fp32 rows, including dQ/dK/dV."""
import argparse
import gc
import time

import torch
from flash_attn import flash_attn_func

GIB = 2**30


def limit_device(limit_gib):
    free, total = torch.cuda.mem_get_info()
    if free < (limit_gib + 9) * GIB:
        raise RuntimeError(f"need {limit_gib + 9} GiB free, found {free/GIB:.1f}")
    torch.cuda.set_per_process_memory_fraction(limit_gib * GIB / total)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(7)


def rel(x, ref):
    return float((x.float() - ref).norm() / ref.norm().clamp_min(1e-12))


def trace_ids(path, samples, n):
    """Retokenize a saved evaluation trace for an isolated numerical test only."""
    import json
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    with open(samples) as f:
        sample = next(s for s in map(json.loads, f) if s["finish_reason"] == "length")
    # The evaluator kept text rather than exact token IDs. Retokenize for a numerical stress test.
    prompt = "<|end_of_text|>" + "".join(
        f"<|start_of_role|>{m['role']}<|end_of_role|>{m['content']}<|end_of_text|>"
        for m in sample["prompt"]) + "<|start_of_role|>assistant<|end_of_role|>"
    ids = tok.encode(prompt + (sample["reasoning"] or "") + (sample["content"] or ""),
                     add_special_tokens=False).ids
    if not ids:
        raise ValueError("empty trace")
    print(f"MB3 problem={sample['problem_id']} tokens={len(ids)} fill={max(0, n-len(ids))}")
    return ids[:n] + [100257]*max(0, n-len(ids)), len(tok.encode(prompt, add_special_tokens=False).ids)


@torch.no_grad()
def mb3_qkv(path, samples, n):
    """Recreate first-layer inputs from real Granite weights and a long saved AIME answer."""
    from safetensors import safe_open
    from transformers.models.granite.modeling_granite import (
        GraniteConfig, GraniteRMSNorm, GraniteRotaryEmbedding, apply_rotary_pos_emb,
    )
    ids = torch.tensor(trace_ids(path, samples, n)[0])
    cfg = GraniteConfig.from_pretrained(path)
    norm = GraniteRMSNorm(cfg.hidden_size, cfg.rms_norm_eps).cuda()
    rope = GraniteRotaryEmbedding(cfg).cuda()
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        emb = f.get_tensor("model.embed_tokens.weight")
        norm.weight.copy_(f.get_tensor("model.layers.0.input_layernorm.weight"))
        weights = [f.get_tensor("model.layers.0.self_attn." + name + "_proj.weight").cuda()
                   for name in ("q", "k", "v")]
        tensors = [torch.empty(1, n, h, 64, device="cuda", dtype=torch.bfloat16) for h in (40, 8, 8)]
        for start in range(0, n, 4096):
            sl = slice(start, min(start+4096, n))
            hidden = emb[ids[sl]].cuda().unsqueeze(0) * cfg.embedding_multiplier
            cos, sin = rope(hidden, torch.arange(sl.start, sl.stop, device="cuda")[None])
            x = norm(hidden)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q, k, v = [torch.nn.functional.linear(x, w).view(1, x.size(1), -1, 64) for w in weights]
                q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            for dest, src in zip(tensors, (q, k, v)):
                dest[:, sl] = src
    return [t.requires_grad_() for t in tensors]


def compare_ck(q, k, v):
    """Use a bounded prefix for direct comparison with the original trainer's SDPA backend."""
    from torch.nn.functional import scaled_dot_product_attention
    from torch.nn.attention import sdpa_kernel, SDPBackend

    n = min(8192, q.size(1))
    dy = torch.randn_like(q[:, :n])
    torch.backends.cuda.preferred_rocm_fa_library("ck")
    def run(ck):
        a, b, c = [t[:, :n].detach().contiguous().requires_grad_() for t in (q, k, v)]
        if ck:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                y = scaled_dot_product_attention(
                    a.transpose(1, 2), b.transpose(1, 2).repeat_interleave(5, dim=1),
                    c.transpose(1, 2).repeat_interleave(5, dim=1), is_causal=True, scale=1/64
                ).transpose(1, 2)
        else:
            y = flash_attn_func(a, b, c, causal=True, softmax_scale=1/64)
        y.backward(dy)
        return y.detach(), a.grad, b.grad, c.grad
    # Original SDPA uses an L^2 workspace, so free other references before running it.
    torch.cuda.empty_cache()
    new, old = run(False), run(True)
    for name, a, b in zip(("out", "dq", "dk", "dv"), new, old):
        head_slice = slice(10, 15) if a.size(2) == 40 else slice(2, 3)
        focus = (a[:,:,head_slice].float() - b[:,:,head_slice].float()).norm().item()
        err = rel(a, b.float())
        print(f"vs SDPA CK L={n} {name} rel={err:.6f}, group2 abs diff={focus:.6f}, "
              f"CK group2 norm={b[:,:,head_slice].float().norm().item():.6f}")
        assert err < .02


def check(n, mb3=None, samples=None, extra_rows=0):
    # Rows around power-of-two boundaries catch offset/index overflows. The reference only
    # constructs these rows. The upstream gradient is zero for all other queries.
    rows = sorted({i for i in (0, 1, 127, 128, 32767, 32768, 65535, 65536, 98304, n-2, n-1) if i < n})
    if extra_rows:
        import random
        rows = sorted(set(rows).union(random.Random(42).sample(range(n), extra_rows)))
    print(f"{len(rows)} query rows checked against fp32")
    pos = torch.tensor(rows, device="cuda")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if mb3:
        q, k, v = mb3_qkv(mb3, samples, n)
        with torch.random.fork_rng(devices=[0]):
            compare_ck(q, k, v)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    else:
        q, k, v = [torch.randn(1, n, h, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                   for h in (40, 8, 8)]
        # Exercise both standard heads and high-magnitude block-0-like scores.
        with torch.no_grad():
            q[:, :, :5].mul_(42)
            k[:, :, :1].mul_(42)
    dy = torch.randn(1, len(rows), 40, 64, device="cuda", dtype=q.dtype)
    t0 = time.monotonic()
    y = flash_attn_func(q, k, v, causal=True, softmax_scale=1/64)
    y[:, pos].backward(dy)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / GIB
    print(f"L={n} peak={peak:.3f} GiB kernel+backward={time.monotonic()-t0:.3f}s", flush=True)
    assert peak < 8 and torch.isfinite(y).all()
    for tensor in (q, k, v):
        assert torch.isfinite(tensor.grad).all()
    with torch.no_grad():
        repeat = flash_attn_func(q, k, v, causal=True, softmax_scale=1/64)
        assert torch.equal(y, repeat), "forward did not repeat exactly"
        del repeat
    mask = torch.arange(n, device="cuda")[None, :] > pos[:, None]
    # Independent checks per KV head, with gradients shared across its five query heads.
    errors, norms = [], []
    for h in range(8):
        s = slice(5*h, 5*h+5)
        qf = q.detach()[0, pos, s].float().transpose(0, 1).requires_grad_()
        kf, vf = [t.detach()[0, :, h].float().requires_grad_() for t in (k, v)]
        scores = (qf @ kf.T) / 64
        ref = scores.masked_fill(mask, -torch.inf).softmax(-1) @ vf
        ref.backward(dy[0, :, s].float().transpose(0, 1))
        errors.append([rel(y.detach()[0, pos, s], ref.detach().transpose(0, 1)),
                       rel(q.grad[0, pos, s], qf.grad.transpose(0, 1)),
                       rel(k.grad[0, :, h], kf.grad), rel(v.grad[0, :, h], vf.grad)])
        norms.append([float(x.norm()) for x in (ref.detach(), qf.grad, kf.grad, vf.grad)])
        if mb3:
            print(h, "max logit", round(float(scores.detach().abs().max()), 1),
                  "ref norms", ["%.5g" % x for x in norms[-1]], "rel", ["%.5g" % x for x in errors[-1]])
    scale = [sum(a[i]**2 for a in norms)**.5 for i in range(4)]
    total = [sum((e[i]*a[i])**2 for e, a in zip(errors, norms))**.5 / scale[i] for i in range(4)]
    print("  global relative L2", [round(x, 6) for x in total])
    if mb3:
        assert max(total) < .02
    groups = [("block0", errors)] if mb3 else [("normal", errors[1:]), ("sharp", errors[:1])]
    for name, group in groups:
        mx = [max(col) for col in zip(*group)]
        print(f"  {name} max relative L2 (out, dq, dk, dv) {[round(x, 6) for x in mx]}", flush=True)
        assert mx[0] < .01 and mx[3] < .02
        if name == "block0":
            # A nearly saturated softmax can have tiny reference dQ/dK. Report the raw
            # relative errors above, and bound even those groups in units of the full norm.
            for h, (err, norm) in enumerate(zip(errors, norms)):
                for i in (1, 2):
                    if err[i] >= .1:
                        frac = err[i] * norm[i] / scale[i]
                        print(f"warning: group {h} {'dq' if i==1 else 'dk'} high relative error, "
                              f"absolute error / global reference norm = {frac:.6f}")
                        assert frac < .005
        else:
            assert max(mx) < (.02 if name == "normal" else .1)


if __name__ == "__main__":
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("--mb3", type=Path)
    p.add_argument("--samples", type=Path)
    p.add_argument("--extra-rows", type=int, default=0)
    p.add_argument("lengths", type=int, nargs="*", default=[32768, 65536, 98317, 131072])
    args = p.parse_args()
    if bool(args.mb3) != bool(args.samples):
        p.error("use --mb3 and --samples together")
    limit_device(10)
    for length in args.lengths:
        check(length, args.mb3, args.samples, args.extra_rows)
