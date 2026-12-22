"""Triton 算子实现：RMSNorm / Softmax / RoPE / SwiGLU.

所有 kernel 均按行（或展平后按块）做单 pass/寄存器内归约，避免中间张量落显存。
数值验证可在无 GPU 环境下用 TRITON_INTERPRET=1 运行（见 tests/test_correctness.py）。
"""
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------- RMSNorm
@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    y = x * rstd * w
    tl.store(y_ptr + row * n_cols + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Row-wise RMSNorm. x: [M, N] (contiguous), weight: [N]."""
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.shape[-1] == weight.numel()
    x2 = x.reshape(-1, x.shape[-1])
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(x2.shape[1])
    _rmsnorm_kernel[(x2.shape[0],)](x2, weight, y, x2.shape[1], eps, BLOCK=BLOCK)
    return y.reshape_as(x)


# ---------------------------------------------------------------- Softmax
@triton.jit
def _softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=-float("inf")).to(tl.float32)
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    denom = tl.sum(num, axis=0)
    y = num / denom
    tl.store(y_ptr + row * n_cols + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Row-wise numerically-stable softmax over the last dimension."""
    assert x.is_contiguous()
    x2 = x.reshape(-1, x.shape[-1])
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(x2.shape[1])
    _softmax_kernel[(x2.shape[0],)](x2, y, x2.shape[1], BLOCK=BLOCK)
    return y.reshape_as(x)


# ---------------------------------------------------------------- RoPE
@triton.jit
def _rope_kernel(x_ptr, cos_ptr, sin_ptr, out_ptr,
                 n_heads, head_dim, half_dim,
                 BLOCK: tl.constexpr):
    row = tl.program_id(0)          # row = token * n_heads + head
    token = row // n_heads
    pair_block = tl.program_id(1)
    pairs = pair_block * BLOCK + tl.arange(0, BLOCK)
    mask = pairs < half_dim
    base = row * head_dim
    x0 = tl.load(x_ptr + base + pairs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + pairs + half_dim, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + token * half_dim + pairs, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(sin_ptr + token * half_dim + pairs, mask=mask, other=0.0).to(tl.float32)
    o0 = x0 * c - x1 * s
    o1 = x0 * s + x1 * c
    tl.store(out_ptr + base + pairs, o0.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + base + pairs + half_dim, o1.to(out_ptr.dtype.element_ty), mask=mask)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding (GPT-NeoX / half-split layout).

    x: [T, H, D] contiguous (or [B, T, H, D] — flattened to [T*H, D]),
    cos/sin: [T, D/2].
    """
    assert x.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()
    D = x.shape[-1]
    assert D % 2 == 0
    half_dim = D // 2
    if x.dim() == 4:  # [B, T, H, D]
        B, T, H, _ = x.shape
        rows, heads = B * T * H, H
        x2 = x.reshape(rows, D)
        cos2 = cos.reshape(T, half_dim).repeat(B, 1)
        sin2 = sin.reshape(T, half_dim).repeat(B, 1)
    elif x.dim() == 3:  # [T, H, D]
        T, H, _ = x.shape
        rows, heads = T * H, H
        x2 = x.reshape(rows, D)
        cos2, sin2 = cos, sin
    else:
        raise ValueError("x must be [T, H, D] or [B, T, H, D]")
    out = torch.empty_like(x2)
    BLOCK = min(triton.next_power_of_2(half_dim), 128)
    _rope_kernel[(rows, triton.cdiv(half_dim, BLOCK))](
        x2, cos2, sin2, out, heads, D, half_dim, BLOCK=BLOCK)
    return out.reshape_as(x)


# ---------------------------------------------------------------- SwiGLU
@triton.jit
def _swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    silu = g * tl.sigmoid(g)
    tl.store(out_ptr + offs, (silu * u).to(out_ptr.dtype.element_ty), mask=mask)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU: silu(gate) * up, single elementwise pass."""
    assert gate.is_contiguous() and up.is_contiguous() and gate.shape == up.shape
    out = torch.empty_like(gate)
    n = gate.numel()
    BLOCK = 1024
    _swiglu_kernel[(triton.cdiv(n, BLOCK),)](gate, up, out, n, BLOCK=BLOCK)
    return out