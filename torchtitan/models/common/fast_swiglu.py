# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SwiGLU for FeedForward's interleaved w13 output ([..., 2F] with gate and up alternating), as a torch.library custom
op with Triton forward and backward kernels that read and write contiguous blocks (math in fp32, bf16 in and out, as
the compiled reference). out = silu(gate) * up; d_gate = d_out * up * s * (1 + gate * (1 - s)), d_up = d_out * silu(gate),
s = sigmoid(gate)."""
import torch
import triton
import triton.language as tl

BLOCK = 2048


@triton.jit
def _fwd(h_ptr, o_ptr, n, BLOCK: tl.constexpr):
    # 64-bit offsets: with 4 x 32K tokens per micro-batch the pair offsets pass 2**31.
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n
    pair = tl.load(
        h_ptr + (offs * 2)[:, None] + tl.arange(0, 2)[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    g, u = tl.split(pair)
    o = g * tl.sigmoid(g) * u
    tl.store(o_ptr + offs, o.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bwd(h_ptr, do_ptr, dh_ptr, n, BLOCK: tl.constexpr):
    # 64-bit offsets: with 4 x 32K tokens per micro-batch the pair offsets pass 2**31.
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n
    pair_offs = (offs * 2)[:, None] + tl.arange(0, 2)[None, :]
    pair = tl.load(h_ptr + pair_offs, mask=mask[:, None], other=0.0).to(tl.float32)
    g, u = tl.split(pair)
    do = tl.load(do_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    dg = do * u * s * (1.0 + g * (1.0 - s))
    du = do * g * s
    tl.store(
        dh_ptr + pair_offs,
        tl.join(dg, du).to(dh_ptr.dtype.element_ty),
        mask=mask[:, None],
    )


@torch.library.custom_op("tt_fast::swiglu_interleaved", mutates_args=())
def swiglu_interleaved(h: torch.Tensor) -> torch.Tensor:
    h = h.contiguous()
    out = h.new_empty(h.shape[:-1] + (h.shape[-1] // 2,))
    n = out.numel()
    _fwd[(triton.cdiv(n, BLOCK),)](h, out, n, BLOCK=BLOCK)
    return out


@swiglu_interleaved.register_fake
def _(h):
    return h.new_empty(h.shape[:-1] + (h.shape[-1] // 2,))


@torch.library.custom_op("tt_fast::swiglu_interleaved_bwd", mutates_args=())
def swiglu_interleaved_bwd(h: torch.Tensor, d_out: torch.Tensor) -> torch.Tensor:
    h, d_out = h.contiguous(), d_out.contiguous()
    dh = torch.empty_like(h)
    n = d_out.numel()
    _bwd[(triton.cdiv(n, BLOCK),)](h, d_out, dh, n, BLOCK=BLOCK)
    return dh


@swiglu_interleaved_bwd.register_fake
def _(h, d_out):
    return torch.empty_like(h)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _backward(ctx, d_out):
    (h,) = ctx.saved_tensors
    return swiglu_interleaved_bwd(h, d_out)


swiglu_interleaved.register_autograd(_backward, setup_context=_setup)
