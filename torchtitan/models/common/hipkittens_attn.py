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

Short documents batched: one HipKittens call per document costs ~170 host-side ops per document and layer, so rows
of many short documents (hundreds per row) are host-bound. Documents shorter than TT_HIPKITTENS_MIN_LEN tokens
(default 4096; 0 gives every document a launch of its own) are grouped by length into power-of-two buckets and run
as one batched HipKittens launch per bucket, zero-padded to the bucket length: causal attention never reaches the
padding after a document, and padded rows add nothing to the gradients. Same kernels throughout; no other
attention implementation (torch's varlen flash attention on ROCm gave intermittent wrong gradients).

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
HK_MIN_LEN = int(os.environ.get("TT_HIPKITTENS_MIN_LEN", "4096"))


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


def _upload(a: np.ndarray, device):
    """A host array to the device without waiting for the GPU: a copy from pageable memory blocks the
    host until the stream drains, a copy from pinned memory is queued like a kernel."""
    return torch.from_numpy(a).pin_memory().to(device, non_blocking=True)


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
        table = _upload(
            np.array([r[:3] for r in rows], dtype=np.int32), device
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


def _rows(t, a: int, n: int):
    """Rows [a, a + n) of a packed [T, H, D] tensor as the kernels' [n, 1, H, D] view."""
    return t[a : a + n].unsqueeze(1)


def _hk_forward(ops, q, k, v, sm_scale: float, out, lse, a: int, b: int):
    """Document [a, b) of the packed q/k/v through hk_attn_fwd; its rows of out [T, Hq, D] and lse [T, Hq] (this
    module's log2 form) are filled.

    The launch covers the document's length rounded up to the kernel's blocks. Where the packed tensors extend that
    far, the kernel reads the rows after the document in place: causal attention never lets the document's rows see
    them. It also writes output rows past b; the documents those rows belong to are computed later and overwrite
    them. Only a document too close to the end of the tensor is copied into a zero-padded buffer."""
    S, (T, Hq, D) = b - a, q.shape
    blk = _hk["blocks"][D]
    sq, skv = _up(S, blk["FWD_Q"]), _up(S, blk["FWD_KV"])
    if a + max(sq, skv) <= T:
        qi, ki, vi, o = (
            _rows(q, a, sq),
            _rows(k, a, skv),
            _rows(v, a, skv),
            _rows(out, a, sq),
        )
    else:
        qi, ki, vi = _hk_in(q[a:b], sq), _hk_in(k[a:b], skv), _hk_in(v[a:b], skv)
        o = (
            _rows(out, a, sq)
            if sq == S
            else torch.empty((sq, 1, Hq, D), device=q.device, dtype=q.dtype)
        )
    l = torch.empty((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    op = ops.hk_attn_fwd_d64 if D == 64 else ops.hk_attn_fwd_d128
    op(qi, ki, vi, o, l, S, S, 1, Hq, k.shape[1], -1, float(sm_scale))
    if o.data_ptr() != out[a:].data_ptr():
        out[a:b].copy_(o[:S, 0])
    l = l[0, :, 0, :S].t()
    ok = (l > HK_LSE_RANGE[0]) & (l < HK_LSE_RANGE[1])
    lse[a:b].copy_(torch.where(ok, l * LOG2E, float("inf")))


def _hk_backward(
    ops, do, q, k, v, out, lse, sm_scale: float, dq, dk, dv, a: int, b: int
):
    """Gradients of _hk_forward for document [a, b); its rows of dq/dk/dv are filled.

    As in the forward, the rows after the document are read in place where they exist. Those padded query rows
    carry other documents' output gradients, so they get lse = +inf: their attention weights are exactly 0 and
    they add exactly 0 to dK and dV. Gradient rows written past b are overwritten by their own documents later."""
    S, (T, Hq, D) = b - a, q.shape
    Hk = k.shape[1]
    blk = _hk["blocks"][D]
    sq = _up(S, math.lcm(blk["FWD_Q"], blk["DQ_Q"], blk["DKDV_Q"], blk["PREP_Q"]))
    skv = _up(S, math.lcm(blk["FWD_KV"], blk["DQ_KV"], blk["DKDV_KV"]))
    in_place = a + max(sq, skv) <= T
    l = torch.empty((1, Hq, 1, sq), device=q.device, dtype=torch.float32)
    l[0, :, 0, :S] = (lse[a:b] * (1.0 / LOG2E)).t()
    l[0, :, 0, S:] = (
        float("inf") if in_place else 0.0
    )  # zero-padded copies have zero output gradients instead
    if in_place:
        ins = (
            _rows(q, a, sq),
            _rows(k, a, skv),
            _rows(v, a, skv),
            _rows(out, a, sq),
            _rows(do, a, sq),
        )
        gq, gk, gv = _rows(dq, a, sq), _rows(dk, a, skv), _rows(dv, a, skv)
    else:
        ins = (
            _hk_in(q[a:b], sq),
            _hk_in(k[a:b], skv),
            _hk_in(v[a:b], skv),
            _hk_in(out[a:b], sq),
            _hk_in(do[a:b], sq),
        )
        gq = (
            _rows(dq, a, sq)
            if sq == S
            else torch.empty((sq, 1, Hq, D), device=q.device, dtype=q.dtype)
        )
        gk = (
            _rows(dk, a, skv)
            if skv == S
            else torch.empty((skv, 1, Hk, D), device=q.device, dtype=k.dtype)
        )
        gv = (
            _rows(dv, a, skv)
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
        *ins,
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
    for g, t in ((gq, dq), (gk, dk), (gv, dv)):
        if g.data_ptr() != t[a:].data_ptr():
            t[a:b].copy_(g[:S, 0])


def _segments(bounds):
    return tuple((a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a)


def _align(D: int) -> int:
    """Sequence length every HipKittens launch is padded to a multiple of (forward and backward)."""
    b = _hk["blocks"][D]
    return math.lcm(*b.values())


_buckets_cache: dict = (
    {}
)  # the last row layout's buckets, reused by every layer and the backward


def _buckets(segs, D: int, device):
    """The batching plan of a row's short documents. A document of n tokens goes to the bucket L = n rounded up
    to the launch alignment, so it carries fewer than that many padding tokens (power-of-two buckets padded up
    to 2x, with causal attention work growing as the square); every bucket's [L, B] batch is a slice of one flat buffer of N
    rows (bucket by bucket, position-major within one). Returns (buckets, gather, pad, real_flat, real_src):
    buckets [(L, B, offset)]; gather [N], the packed row each flat row is read from (a padding row reads its
    document's first row, so it holds finite values); pad, the flat padding rows; real_flat / real_src, the flat
    and packed rows of every real token, in the same order."""
    key = (segs, device)
    if _buckets_cache.get("key") == key:
        return _buckets_cache["value"]
    align = _align(D)
    groups: dict = {}
    for a, b in segs:
        L = _up(b - a, align)
        groups.setdefault(L, []).append((a, b))
    buckets, gather, pad, real_flat, real_src = [], [], [], [], []
    off = 0
    for L in sorted(groups):
        docs = groups[L]
        B = len(docs)
        g = np.empty((L, B), dtype=np.int64)
        for j, (a, b) in enumerate(docs):
            n = b - a
            g[:n, j] = np.arange(a, b)
            g[n:, j] = a
            pos = np.arange(n, dtype=np.int64) * B + j + off
            real_flat.append(pos)
            real_src.append(np.arange(a, b, dtype=np.int64))
            pad.append(np.arange(n, L, dtype=np.int64) * B + j + off)
        gather.append(g.reshape(-1))
        buckets.append((L, B, off))
        off += L * B
    t = lambda x: _upload(np.concatenate(x), device)  # noqa: E731
    value = (buckets, t(gather), t(pad), t(real_flat), t(real_src))
    _buckets_cache.update(key=key, value=value)
    return value


def _gather(t, plan, zero_padding: bool):
    """All buckets' rows of a packed [T, H, D] tensor in one flat [N, H, D] buffer (one gather); padding rows zeroed
    only where the kernels need zeros."""
    _, gather, pad, _, _ = plan
    p = t.index_select(0, gather)
    if zero_padding:
        p.index_fill_(0, pad, 0)
    return p


def _bucket(flat, L: int, B: int, off: int):
    return flat[off : off + L * B].view((L, B) + tuple(flat.shape[1:]))


def _hk_forward_buckets(ops, q, k, v, sm_scale: float, out, lse, plan):
    """The short documents, zero-padded to their bucket length, one hk_attn_fwd launch per bucket. Causal attention
    never reaches the padding after a document, so its real rows are what a launch of its own computes; a query row
    of zeros keeps the padded rows' scores finite."""
    buckets, _, _, real_flat, real_src = plan
    Hq, D = q.shape[1], q.shape[2]
    qf, kf, vf = (
        _gather(q, plan, True),
        _gather(k, plan, False),
        _gather(v, plan, False),
    )
    of = torch.empty_like(qf)
    lf = torch.empty((qf.shape[0], Hq), device=q.device, dtype=torch.float32)
    op = ops.hk_attn_fwd_d64 if D == 64 else ops.hk_attn_fwd_d128
    for L, B, off in buckets:
        l = torch.empty((B, Hq, 1, L), device=q.device, dtype=torch.float32)
        op(
            _bucket(qf, L, B, off),
            _bucket(kf, L, B, off),
            _bucket(vf, L, B, off),
            _bucket(of, L, B, off),
            l,
            L,
            L,
            B,
            Hq,
            k.shape[1],
            -1,
            float(sm_scale),
        )
        lf[off : off + L * B] = l[:, :, 0, :].permute(2, 0, 1).reshape(L * B, Hq)
    out.index_copy_(0, real_src, of.index_select(0, real_flat))
    lb = lf.index_select(0, real_flat)
    ok = (lb > HK_LSE_RANGE[0]) & (lb < HK_LSE_RANGE[1])
    lse.index_copy_(0, real_src, torch.where(ok, lb * LOG2E, float("inf")))


def _hk_backward_buckets(ops, do, q, k, v, out, lse, sm_scale: float, dq, dk, dv, plan):
    """Gradients of _hk_forward_buckets. Padded rows carry zero queries, a zero output gradient and lse = 0, so
    their scores are 0 and they add nothing to dK/dV."""
    buckets, _, pad, real_flat, real_src = plan
    Hq, D = q.shape[1], q.shape[2]
    Hk = k.shape[1]
    qf, kf, vf = (
        _gather(q, plan, True),
        _gather(k, plan, False),
        _gather(v, plan, False),
    )
    of, dof = _gather(out, plan, False), _gather(do, plan, True)
    lf = lse.index_select(0, plan[1]) * (1.0 / LOG2E)
    lf.index_fill_(0, pad, 0)
    gqf, gkf, gvf = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
    op = ops.hk_attn_bwd_d64 if D == 64 else ops.hk_attn_bwd_d128
    for L, B, off in buckets:
        l = (
            lf[off : off + L * B]
            .view(L, B, Hq)
            .permute(1, 2, 0)
            .unsqueeze(2)
            .contiguous()
        )
        delta = torch.empty((B, Hq, 1, L), device=q.device, dtype=torch.float32)
        lneg = torch.empty_like(delta)
        n_split = int(ops.hk_attn_dkdv_head_split(D, L, L, B, Hq, Hk, -1))
        if n_split not in (1, 2, 4, 5, 8):
            n_split = 1
        while n_split > 1 and n_split * L * B * Hk * D * 2 >= 2**32:
            n_split //= 2
        gk = _bucket(gkf, L, B, off)
        if n_split > 1:
            wsk = torch.empty((n_split * L, B, Hk, D), device=q.device, dtype=k.dtype)
            wsv = torch.empty_like(wsk)
        else:
            wsk = wsv = gk
        op(
            _bucket(qf, L, B, off),
            _bucket(kf, L, B, off),
            _bucket(vf, L, B, off),
            _bucket(of, L, B, off),
            _bucket(dof, L, B, off),
            _bucket(gqf, L, B, off),
            gk,
            _bucket(gvf, L, B, off),
            l,
            delta,
            lneg,
            wsk,
            wsv,
            L,
            L,
            B,
            Hq,
            Hk,
            -1,
            float(sm_scale),
            n_split,
        )
    dq.index_copy_(0, real_src, gqf.index_select(0, real_flat))
    dk.index_copy_(0, real_src, gkf.index_select(0, real_flat))
    dv.index_copy_(0, real_src, gvf.index_select(0, real_flat))


def _split(segs):
    """(documents with a HipKittens launch of their own, documents batched by length)."""
    return (
        tuple(s for s in segs if s[1] - s[0] >= HK_MIN_LEN),
        tuple(s for s in segs if s[1] - s[0] < HK_MIN_LEN),
    )


def attn_forward(q, k, v, sm_scale: float, bounds=None, *, segs=None):
    """Causal attention over the documents of a packed row. q [T, Hq, D], k/v [T, Hk, D] (contiguous); ``bounds``
    lists the documents' token boundaries (or ``segs`` their (start, end) pairs). Returns (out [T, Hq, D],
    lse2 [T, Hq] fp32); lse2 is log2 of each row's sum of exp2(scaled scores * log2(e)), as attn_backward reads it.
    Rows outside the documents hold no defined values.
    """
    S, Hq, D = q.shape
    Hk = k.shape[1]
    ops = _hk_ops(D, q.dtype)
    if segs is None:
        segs = _segments(bounds)
    out = torch.empty_like(q)
    lse = torch.empty(S, Hq, device=q.device, dtype=torch.float32)
    own, short = _split(segs)
    for (
        a,
        b,
    ) in (
        own
    ):  # in order: each launch may write rows that later documents own and overwrite
        _hk_forward(ops, q, k, v, sm_scale, out, lse, a, b)
    if short:
        _hk_forward_buckets(
            ops, q, k, v, sm_scale, out, lse, _buckets(short, D, q.device)
        )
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
    """Gradients of attn_forward: (dq, dk, dv); rows outside the documents hold no defined values."""
    D = q.shape[-1]
    ops = _hk_ops(D, q.dtype)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    own, short = _split(segs if segs is not None else _segments(bounds))
    for a, b in own:  # in order, as in attn_forward
        _hk_backward(ops, do, q, k, v, out, lse, sm_scale, dq, dk, dv, a, b)
    if short:
        _hk_backward_buckets(
            ops,
            do,
            q,
            k,
            v,
            out,
            lse,
            sm_scale,
            dq,
            dk,
            dv,
            _buckets(short, D, q.device),
        )
    return dq, dk, dv


_host_bounds: dict = {}


def remember_bounds(cu_seqlens: torch.Tensor, bounds: list) -> None:
    """Record the host copy of a micro-batch's cu_seqlens when its attention metadata is built (one
    device-to-host copy there). Every layer's forward and backward then reads it here instead of
    copying cu_seqlens to the host again, which would wait for the GPU to drain each time."""
    _host_bounds.clear()
    _host_bounds[(cu_seqlens.data_ptr(), cu_seqlens.numel())] = bounds


def _bounds(cu_seqlens: torch.Tensor) -> list:
    b = _host_bounds.get((cu_seqlens.data_ptr(), cu_seqlens.numel()))
    return b if b is not None else cu_seqlens.tolist()


def varlen_forward(q, k, v, cu_seqlens, sm_scale: float):
    """attn_forward for documents packed along dim 0 (cu_seqlens as in flash-attn). Returns (out, lse2)."""
    bounds = _bounds(cu_seqlens)
    out, lse = attn_forward(q, k, v, sm_scale, segs=_segments(bounds))
    if bounds[-1] < q.shape[0]:  # padding after the last document
        out[bounds[-1] :] = 0
        lse[bounds[-1] :] = 0
    return out, lse


def varlen_backward(do, q, k, v, out, lse, cu_seqlens, sm_scale: float):
    """attn_backward for documents packed along dim 0. Returns (dq, dk, dv)."""
    bounds = _bounds(cu_seqlens)
    dq, dk, dv = attn_backward(do, q, k, v, out, lse, sm_scale, segs=_segments(bounds))
    if bounds[-1] < q.shape[0]:
        dq[bounds[-1] :] = 0
        dk[bounds[-1] :] = 0
        dv[bounds[-1] :] = 0
    return dq, dk, dv


# Host copy of the next forward's positions (on by default; TT_HK_HOST_BOUNDS=0 turns it off). The trainer records
# it before moving the batch to the GPU; the attention metadata then builds the document boundaries on the host
# instead of a nonzero and a device-to-host copy that wait for the GPU to drain in every micro-batch.
# TT_HK_HOST_BOUNDS_CHECK=N also builds them on the device for the first N micro-batches and asserts both are equal.
HOST_BOUNDS = os.environ.get("TT_HK_HOST_BOUNDS", "1") == "1"
_host_bounds_checks_left = [int(os.environ.get("TT_HK_HOST_BOUNDS_CHECK", "0"))]
_pending_host_positions: list = []


def set_pending_host_positions(
    positions: torch.Tensor, padding_mask: torch.Tensor | None = None
) -> None:
    # Whether the batch has any padding, known on the host: with none, document starts are exactly positions == 0
    # even when an all-False padding_mask is passed along (as the Megatron loader does).
    has_padding = (
        None
        if padding_mask is None
        else bool(padding_mask.any())
        if padding_mask.device.type == "cpu"
        else True
    )
    _pending_host_positions[:] = [(positions, has_padding)]


def take_pending_host_positions(num_tokens: int, padding_mask_given: bool = False):
    if not _pending_host_positions:
        return None
    p, has_padding = _pending_host_positions.pop()
    if padding_mask_given and has_padding is not False:
        return None
    return p.reshape(-1) if p.device.type == "cpu" and p.numel() == num_tokens else None
