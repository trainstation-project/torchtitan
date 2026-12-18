# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Causal varlen attention on MI355X with AMD's HipKittens kernels (from Primus-Turbo), as used by
TT_HIPKITTENS_ATTN=1 (see attention.py).

Scope: causal self-attention over documents packed along dim 0 ([tokens, heads, head_dim], flash-attn's varlen
layout), grouped-query heads, bf16, head dim 64 or 128. HipKittens takes one document per call; its compiled
library is loaded from HIPKITTENS_LIB (Primus-Turbo's primus_turbo/pytorch/_C*.so; Primus-Turbo itself does not
have to be importable).

Kernel choice by document length: one HipKittens call per document costs ~170 host-side ops per document and
layer, so rows of many short documents (hundreds per row) are host-bound. Documents shorter than
TT_HIPKITTENS_MIN_LEN tokens (default 16384; 0 sends every document to HipKittens) are gathered and run in one
call of torch's varlen flash attention (aten._flash_attention_forward/backward); longer ones stay on HipKittens.
At 4096 a Phase 1 run had gradient-norm spikes (2 of 24 steps) that 16384 and all-HipKittens did not; not yet
explained, so 4096 is not the default.

HipKittens' forward keeps no running maximum in the softmax, so rows with very large scores overflow fp32
(about 0.3% of rows on Granite-4.1-3B). Those rows get lse = inf here and a Triton kernel recomputes them with the
usual online softmax before the backward uses them.
"""

import math
import os

import numpy as np
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
HK_MIN_LEN = int(os.environ.get("TT_HIPKITTENS_MIN_LEN", "16384"))


@triton.jit
def _fwd_running(
    q,
    k_base,
    v_base,
    offs_m,
    seqlen,
    n_full,
    end_n,
    todo,
    qscale,
    stride_ks,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Key loop with a running row maximum (the usual online softmax): exact for any scores.
    Returns (acc, l_i, m_i) with out = acc / l_i and lse2 = m_i + log2(l_i). ``todo`` = 0 skips it."""
    offs_d = tl.arange(0, D)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    # Key blocks entirely below the diagonal for every row of this query block: no mask.
    for j in range(0, n_full * todo):
        offs_n = j * BLOCK_N + tl.arange(0, BLOCK_N)
        kT = tl.load(k_base + offs_n[None, :] * stride_ks + offs_d[:, None])
        v = tl.load(v_base + offs_n[:, None] * stride_ks + offs_d[None, :])
        qk = tl.dot(q, kT) * qscale
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    # Key blocks crossing the diagonal.
    for start_n in range(n_full * BLOCK_N * todo, end_n * todo, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seqlen
        kT = tl.load(
            k_base + offs_n[None, :] * stride_ks + offs_d[:, None],
            mask=mask_n[None, :],
            other=0.0,
        )
        v = tl.load(
            v_base + offs_n[:, None] * stride_ks + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        qk = tl.dot(q, kT) * qscale
        keep = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        qk = tl.where(keep, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    return acc, l_i, m_i


@triton.jit
def _repair_kernel(
    Q,
    K,
    V,
    O,
    LSE,
    BLK,
    qscale,
    stride_qs,
    stride_qh,
    stride_ks,
    stride_kh,
    stride_ls,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PERM=None,
    HEAD_MAJOR: tl.constexpr = False,
):
    """Recompute one query block of one head if HipKittens left a non-finite lse in any of its rows
    (otherwise do nothing): out and lse2 (log2 of the row's sum of exp2 scores) with the usual online softmax."""
    if HEAD_MAJOR:  # grid (heads, blocks): see _head_perm
        blk = tl.program_id(1)
        hq = tl.load(PERM + tl.program_id(0))
    else:
        blk = tl.program_id(0)
        hq = tl.program_id(1)
    # One row of the block table per query block of every document: (first token, length, block index).
    doc = tl.load(BLK + 3 * blk)
    seqlen = tl.load(BLK + 3 * blk + 1)
    pid_m = tl.load(BLK + 3 * blk + 2)
    Q = Q + doc * stride_qs
    K = K + doc * stride_ks
    V = V + doc * stride_ks
    O = O + doc * stride_qs
    LSE = LSE + doc * stride_ls
    hk = hq // GROUP
    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < seqlen
    q = tl.load(
        Q + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )
    k_base = K + hk * stride_kh
    v_base = V + hk * stride_kh
    n_full = start_m // BLOCK_N
    end_n = tl.minimum(start_m + BLOCK_M, seqlen)
    o_ptrs = O + hq * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :]
    l_ptrs = LSE + hq + offs_m * stride_ls

    prev = tl.load(l_ptrs, mask=mask_m, other=0.0)
    todo = tl.max(
        tl.where(tl.abs(prev) < 3.0e38, 0, 1), 0
    )  # NaN and inf both fail the compare
    mask_o = mask_m & (todo > 0)
    acc, l_i, m_i = _fwd_running(
        q,
        k_base,
        v_base,
        offs_m,
        seqlen,
        n_full,
        end_n,
        todo,
        qscale,
        stride_ks,
        D,
        BLOCK_M,
        BLOCK_N,
    )
    tl.store(o_ptrs, (acc / l_i[:, None]).to(O.dtype.element_ty), mask=mask_o[:, None])
    tl.store(l_ptrs, m_i + tl.math.log2(l_i), mask=mask_o)


# Launch configuration of the repair kernel (MI355X).
REPAIR_CFG = {
    "BLOCK_M": 256,
    "BLOCK_N": 64,
    "num_warps": 4,
    "waves_per_eu": 0,
    "matrix_instr_nonkdim": 16,
}
NUM_XCD = 8  # MI300X / MI325X / MI355X: 8 compute dies, each with its own L2; work groups go to them round-robin
_perm_cache = {}


def _head_perm(Hq: int, Hk: int, device):
    """Order of query heads along grid dim 0 for the head-major layout.

    Work group i runs on die i % NUM_XCD. With the heads on the fast grid axis and Hq a multiple of
    NUM_XCD, every program of one head lands on one die; query heads that share a KV head go to the same
    die where the head counts allow it (they read the same K/V). Returns None when the layout does not
    apply (the kernels then use the block-major grid).
    """
    if Hq % NUM_XCD:
        return None
    key = (Hq, Hk, str(device))
    if key not in _perm_cache:
        heads, group = list(range(Hq)), Hq // Hk
        buckets = [
            [h for h in heads if (h // group) % NUM_XCD == x] for x in range(NUM_XCD)
        ]
        if len({len(b) for b in buckets}) == 1:
            heads = [buckets[i % NUM_XCD][i // NUM_XCD] for i in range(Hq)]
        _perm_cache[key] = torch.tensor(heads, device=device, dtype=torch.int32)
    return _perm_cache[key]


_table_cache = {}


def _block_table(segs, block: int, device):
    """int32 [n_blocks, 3] rows of (document's first token, document length, block index in the document),
    one per ``block``-token block of every document in ``segs`` (a tuple of (first token, end) pairs),
    so a single launch covers a whole packed row.

    Rows are ordered by decreasing work (blocks late in a document attend to the most keys), so the tail
    of the launch is short programs.
    """
    key = (segs, block, str(device))
    table = _table_cache.get(key)
    if table is None:
        rows = []
        for a, b in segs:
            n = -(-(b - a) // block)
            rows += [(a, b - a, i, i) for i in range(n)]
        rows.sort(key=lambda r: -r[3])
        table = torch.tensor(
            [r[:3] for r in rows], dtype=torch.int32, device=device
        ).reshape(-1, 3)
        if len(_table_cache) >= 256:
            _table_cache.clear()
        _table_cache[key] = table
    return table


def _launch(kernel, n_blocks: int, Hq: int, perm, args, kwargs):
    if perm is None:
        kernel[(n_blocks, Hq)](*args, **kwargs)
    else:
        kernel[(Hq, n_blocks)](*args, PERM=perm, HEAD_MAJOR=True, **kwargs)


def _strides(x: torch.Tensor) -> tuple[int, int]:
    assert x.is_contiguous() and x.dim() == 3
    assert x.numel() < 2**31, "int32 offsets"
    return x.stride(0), x.stride(1)


HK_LIB = os.environ.get("HIPKITTENS_LIB", "")
HK_LSE_RANGE = (
    -60.0,
    66.0,
)  # natural-log lse outside this is too close to fp32's limits for a zero reference
_hk = {}


def _hk_ops(D: int, dtype):
    """Primus-Turbo's HipKittens ops, loaded once from HIPKITTENS_LIB."""
    assert (
        HK_LIB
    ), "TT_HIPKITTENS_ATTN=1 needs HIPKITTENS_LIB=<Primus-Turbo build>/primus_turbo/pytorch/_C*.so"
    assert dtype is torch.bfloat16 and D in (
        64,
        128,
    ), f"HipKittens attention needs bf16, head dim 64 or 128: {dtype}, {D}"
    if "ops" not in _hk:
        torch.ops.load_library(HK_LIB)
        ops = torch.ops.primus_turbo_cpp_extension
        names = ("FWD_Q", "FWD_KV", "DQ_Q", "DQ_KV", "DKDV_Q", "DKDV_KV", "PREP_Q")
        _hk["blocks"] = {
            d: dict(zip(names, (int(x) for x in ops.hk_attn_block_sizes(d))))
            for d in (64, 128)
        }
        _hk["ops"] = ops
    return _hk["ops"]


def _up(n: int, m: int) -> int:
    return -(-n // m) * m


def _hk_in(t, n: int):
    """[S, H, D] -> the kernels' [n, 1, H, D], zero-padded past S (a view when S == n)."""
    if t.shape[0] == n:
        return t.unsqueeze(1)
    p = t.new_zeros((n, 1) + tuple(t.shape[1:]))
    p[: t.shape[0], 0] = t
    return p


def _hk_forward(ops, q, k, v, sm_scale: float, out, lse):
    """One document through hk_attn_fwd; out [S, Hq, D] and lse [S, Hq] (this module's log2 form) are filled."""
    S, Hq, D = q.shape
    blk = _hk["blocks"][D]
    sq, skv = _up(S, blk["FWD_Q"]), _up(S, blk["FWD_KV"])
    o = (
        out.unsqueeze(1)
        if sq == S
        else torch.empty((sq, 1, Hq, D), device=q.device, dtype=q.dtype)
    )
    l = torch.empty((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    op = ops.hk_attn_fwd_d64 if D == 64 else ops.hk_attn_fwd_d128
    op(
        _hk_in(q, sq),
        _hk_in(k, skv),
        _hk_in(v, skv),
        o,
        l,
        S,
        S,
        1,
        Hq,
        k.shape[1],
        -1,
        float(sm_scale),
    )
    if sq != S:
        out.copy_(o[:S, 0])
    l = l[0, :, 0, :S].t()
    ok = (l > HK_LSE_RANGE[0]) & (l < HK_LSE_RANGE[1])
    lse.copy_(torch.where(ok, l * LOG2E, float("inf")))


def _hk_backward(ops, do, q, k, v, out, lse, sm_scale: float, dq, dk, dv):
    """One document through hk_attn_bwd; dq/dk/dv are filled."""
    S, Hq, D = q.shape
    Hk = k.shape[1]
    blk = _hk["blocks"][D]
    sq = _up(S, math.lcm(blk["FWD_Q"], blk["DQ_Q"], blk["DKDV_Q"], blk["PREP_Q"]))
    skv = _up(S, math.lcm(blk["FWD_KV"], blk["DQ_KV"], blk["DKDV_KV"]))
    l = torch.zeros((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    l[0, :, 0, :S] = (lse * (1.0 / LOG2E)).t()
    gq = (
        dq.unsqueeze(1)
        if sq == S
        else torch.empty((sq, 1, Hq, D), device=q.device, dtype=q.dtype)
    )
    gk = (
        dk.unsqueeze(1)
        if skv == S
        else torch.empty((skv, 1, Hk, D), device=q.device, dtype=k.dtype)
    )
    gv = (
        dv.unsqueeze(1)
        if skv == S
        else torch.empty((skv, 1, Hk, D), device=q.device, dtype=k.dtype)
    )
    delta = torch.empty((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    lneg = torch.empty((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    n_split = int(ops.hk_attn_dkdv_head_split(D, S, S, 1, Hq, Hk, -1))
    if n_split not in (1, 2, 4, 5, 8):
        n_split = 1
    while n_split > 1 and n_split * skv * Hk * D * 2 >= 2**32:
        n_split //= 2
    if n_split > 1:  # workspace for the kernel's partial sums over the GQA group
        wsk = torch.empty((n_split * skv, 1, Hk, D), device=q.device, dtype=k.dtype)
        wsv = torch.empty_like(wsk)
    else:
        wsk = wsv = gk
    op = ops.hk_attn_bwd_d64 if D == 64 else ops.hk_attn_bwd_d128
    op(
        _hk_in(q, sq),
        _hk_in(k, skv),
        _hk_in(v, skv),
        _hk_in(out, sq),
        _hk_in(do, sq),
        gq,
        gk,
        gv,
        l,
        delta,
        lneg,
        wsk,
        wsv,
        S,
        S,
        1,
        Hq,
        Hk,
        -1,
        float(sm_scale),
        n_split,
    )
    if sq != S:
        dq.copy_(gq[:S, 0])
    if skv != S:
        dk.copy_(gk[:S, 0])
        dv.copy_(gv[:S, 0])


def _segments(bounds):
    return tuple((a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a)


def attn_forward(q, k, v, sm_scale: float, bounds=None, *, segs=None):
    """Causal attention over the documents of a packed row. q [T, Hq, D], k/v [T, Hk, D] (contiguous); ``bounds``
    lists the documents' token boundaries (or ``segs`` their (start, end) pairs), and tokens outside them are left
    untouched. Returns (out [T, Hq, D], lse2 [T, Hq] fp32); lse2 is log2 of each row's sum of exp2(scaled scores *
    log2(e)), as attn_backward reads it.
    """
    S, Hq, D = q.shape
    Hk = k.shape[1]
    ops = _hk_ops(D, q.dtype)
    if segs is None:
        segs = _segments(bounds)
    out = torch.empty_like(q)
    lse = torch.empty(S, Hq, device=q.device, dtype=torch.float32)
    for a, b in segs:
        _hk_forward(ops, q[a:b], k[a:b], v[a:b], sm_scale, out[a:b], lse[a:b])
    if (
        segs
    ):  # repair pass: rows HipKittens could not represent (lse = inf) are recomputed here
        qs, qh = _strides(q)
        ks, kh = _strides(k)
        _strides(v)
        cfg = dict(REPAIR_CFG)
        table = _block_table(segs, cfg["BLOCK_M"], q.device)
        _launch(
            _repair_kernel,
            table.shape[0],
            Hq,
            _head_perm(Hq, Hk, q.device),
            (q, k, v, out, lse, table, sm_scale * LOG2E, qs, qh, ks, kh, Hq),
            dict(GROUP=Hq // Hk, D=D, **cfg),
        )
    return out, lse


def attn_backward(do, q, k, v, out, lse, sm_scale: float, bounds=None, *, segs=None):
    """Gradients of attn_forward: (dq, dk, dv); rows outside the documents are left untouched."""
    ops = _hk_ops(q.shape[-1], q.dtype)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    for a, b in segs if segs is not None else _segments(bounds):
        _hk_backward(
            ops,
            do[a:b],
            q[a:b],
            k[a:b],
            v[a:b],
            out[a:b],
            lse[a:b],
            sm_scale,
            dq[a:b],
            dk[a:b],
            dv[a:b],
        )
    return dq, dk, dv


_short = (
    {}
)  # the last row layout's short-document gather index, reused by every layer and the backward


def _split(bounds, device):
    """(long segments, short-document gather) of a packed row: the gather is None or (token index, cu_seqlens,
    longest length) of the documents shorter than HK_MIN_LEN, concatenated."""
    segs = _segments(bounds)
    long_segs = tuple(s for s in segs if s[1] - s[0] >= HK_MIN_LEN)
    short_segs = tuple(s for s in segs if s[1] - s[0] < HK_MIN_LEN)
    if not short_segs:
        return long_segs, None
    key = (short_segs, device)
    if _short.get("key") != key:
        lens = np.array([b - a for a, b in short_segs], dtype=np.int64)
        idx = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in short_segs])
        cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
        _short.update(
            key=key,
            gather=(
                torch.from_numpy(idx).to(device),
                torch.from_numpy(cu).to(device),
                int(lens.max()),
            ),
        )
    return long_segs, _short["gather"]


def varlen_forward(q, k, v, cu_seqlens, sm_scale: float):
    """attn_forward for documents packed along dim 0 (cu_seqlens as in flash-attn). Returns (out, lse): lse2 in
    the rows of documents on HipKittens, the natural-log LSE of torch's varlen kernel in the rows of short ones
    (each backward reads only its own rows)."""
    bounds = cu_seqlens.tolist()
    long_segs, short = _split(bounds, q.device)
    out, lse = attn_forward(q, k, v, sm_scale, segs=long_segs)
    if short is not None:
        idx, cu, longest = short
        o, l, *_ = torch.ops.aten._flash_attention_forward(
            q[idx],
            k[idx],
            v[idx],
            cu,
            cu,
            longest,
            longest,
            0.0,
            True,
            False,
            scale=sm_scale,
        )
        out[idx] = o
        lse[idx] = l.t()
    if bounds[-1] < q.shape[0]:  # padding after the last document
        out[bounds[-1] :] = 0
        lse[bounds[-1] :] = 0
    return out, lse


def varlen_backward(do, q, k, v, out, lse, cu_seqlens, sm_scale: float):
    """attn_backward for documents packed along dim 0. Returns (dq, dk, dv)."""
    bounds = cu_seqlens.tolist()
    long_segs, short = _split(bounds, q.device)
    dq, dk, dv = attn_backward(do, q, k, v, out, lse, sm_scale, segs=long_segs)
    if short is not None:
        idx, cu, longest = short
        # Without dropout the kernel reads neither the RNG state nor the unused tensor.
        rng, unused = torch.zeros(2, dtype=torch.int64, device=q.device), torch.empty(
            0, device=q.device
        )
        dq[idx], dk[idx], dv[idx] = torch.ops.aten._flash_attention_backward(
            do[idx],
            q[idx],
            k[idx],
            v[idx],
            out[idx],
            lse[idx].t().contiguous(),
            cu,
            cu,
            longest,
            longest,
            0.0,
            True,
            rng,
            unused,
            scale=sm_scale,
        )
    if bounds[-1] < q.shape[0]:
        dq[bounds[-1] :] = 0
        dk[bounds[-1] :] = 0
        dv[bounds[-1] :] = 0
    return dq, dk, dv
