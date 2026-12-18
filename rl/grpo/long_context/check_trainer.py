"""Exercise the trainer's HF load, bf16 checkpointing, GRPO loss and optimizer on a reduced Granite."""
import argparse
import gc
import sys
import tempfile
from pathlib import Path

import torch
from transformers import GraniteConfig, GraniteForCausalLM

from check_kernel import limit_device, trace_ids

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trainer as T  # noqa: E402

DEV = torch.device("cuda", 0)
ARGS = argparse.Namespace(fa_library="flash2", no_grad_checkpoint=False, max_len=131072, token_budget=131072,
                          nograd_token_budget=131072, pad_id=3, head_chunk=4096, clip_low=.2, clip_high=.28, clip_c=10.)


def sample(n, adv, prompt=17):
    return dict(seq=torch.randint(4, 512, (n,)).tolist(), n_prompt=prompt, adv=adv, group=0)


def padded_check(model, path):
    # Use the original fp32 eager equations with each example unpadded as an independent reference.
    ref = GraniteForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager").to(DEV)
    ref.config.use_cache = False
    samples = [sample(257, 1), sample(129, -1)]
    h, targets, counts = T.hidden_of_response_tokens(model, [0, 1], samples, 3, DEV)
    with torch.no_grad():
        hr = torch.cat([T.hidden_of_response_tokens(ref, [i], samples, 3, DEV)[0] for i in (0, 1)])
        assert counts == [240, 112]
        err = float((hr - h).norm() / hr.norm())
        print("padded vs fp32 unpadded relative error", err)
        assert err < .04
        change = [dict(s, seq=s["seq"][:80] + [55]*(len(s["seq"])-80)) for s in samples]
        hc = T.hidden_of_response_tokens(model, [0, 1], change, 3, DEV)[0]
        for start in (0, counts[0]):
            assert torch.equal(h[start:start+64], hc[start:start+64]), "future token leaked"
    grad = torch.randn_like(h)
    h.backward(grad)
    h2 = torch.cat([T.hidden_of_response_tokens(ref, [i], samples, 3, DEV)[0] for i in (0, 1)])
    h2.backward(grad)
    cos = torch.nn.functional.cosine_similarity
    sims = [float(cos(p.grad.flatten(), r.grad.flatten(), dim=0)) for p, r in zip(model.parameters(), ref.parameters())
            if p.grad is not None and r.grad is not None]
    print("min parameter grad cosine vs fp32", min(sims))
    assert min(sims) > .98
    model.zero_grad(set_to_none=True)


def update(model, optimizer, length, trace=None):
    # Two sequences with opposite advantages. Count every response including the last token.
    if trace is not None:
        ids, prompt = trace
        assert len(ids) == length and 0 < prompt < length
        # Artificial +/- advantages for a disposable memory test. Never export weights.
        samples = [dict(seq=ids, n_prompt=prompt, adv=-1, group=0),
                   dict(seq=ids[:prompt+200] + [100257], n_prompt=prompt, adv=1, group=0)]
    else:
        samples = [sample(length, 1), sample(301, -1)]
        samples[1]["seq"][:17] = samples[0]["seq"][:17]
    batches = T.microbatches([0, 1], samples, ARGS.token_budget)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    old = T.old_logprobs(model, batches, samples, ARGS, DEV)
    stats = torch.zeros(T.N_STATS, dtype=torch.float64, device=DEV)
    optimizer.zero_grad(set_to_none=True)
    for batch in batches:
        T.add_stats(stats, T.accumulate_gradients(model, batch, samples, old, ARGS, DEV))
    expected = sum(len(s["seq"]) - s["n_prompt"] for s in samples)
    assert stats[6] == expected and stats[1] == expected and stats[-1] == 0, stats.tolist()
    assert all(p.grad is not None for p in model.parameters())
    for p in model.parameters():
        p.grad.div_(expected)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    assert norm > 0
    before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(model.model.layers[0].self_attn.q_proj.weight, before)
    print(f"L={length} response_tokens={expected} max_abs_log_ratio={stats[-1].item()} "
          f"grad_norm={norm.item():.6f} peak_GiB={torch.cuda.max_memory_allocated()/2**30:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full-mb3", type=Path, help="disposable single-GPU update, requires an idle GPU")
    p.add_argument("--samples", type=Path, help="AIME samples.jsonl with a length-limited response")
    opts = p.parse_args()
    if bool(opts.full_mb3) != bool(opts.samples):
        p.error("use --full-mb3 and --samples together")
    if opts.full_mb3:
        free, total = torch.cuda.mem_get_info()
        if free < 260 * 2**30 or total-free > 4 * 2**30:
            raise SystemExit("Full MB3 smoke test requires an idle GPU with >=260 GiB free. No model loaded.")
        ARGS.pad_id = 100256
        trace = trace_ids(opts.full_mb3, opts.samples, ARGS.max_len)
        model = T.policy_from_pretrained(opts.full_mb3, ARGS, DEV).to(DEV).train()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        params = list(model.parameters())
        optimizer = torch.optim.AdamW([{"params": [w for w in params if w.ndim > 1], "weight_decay": .1},
                                       {"params": [w for w in params if w.ndim <= 1], "weight_decay": 0.}],
                                      lr=1e-6, betas=(.9, .98), fused=True)
        T.allocate_optimizer_state(optimizer, params)
        update(model, optimizer, ARGS.max_len, trace)
        return
    limit_device(10)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "policy"
        config = GraniteConfig(hidden_size=320, intermediate_size=768, num_attention_heads=5, num_key_value_heads=1,
                               num_hidden_layers=2, attention_multiplier=1/64, logits_scaling=10., embedding_multiplier=12.,
                               residual_multiplier=.22, max_position_embeddings=131072, vocab_size=512, pad_token_id=3,
                               bos_token_id=2, eos_token_id=2, tie_word_embeddings=False, attention_dropout=0.)
        GraniteForCausalLM(config).save_pretrained(path)
        model = T.policy_from_pretrained(path, ARGS, DEV).to(DEV).train()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        assert all(p.dtype == torch.float32 for p in model.parameters())
        assert model.model.layers[0].self_attn.config._attn_implementation == "flash_attention_2"
        padded_check(model, path)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)
        for length in (32768, 65536, 98317, 131072):
            update(model, optimizer, length)


if __name__ == "__main__":
    main()
