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

# ---------------------------------------------------------------- Fused Residual Add + RMSNorm
@triton.jit
def _fused_add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, y_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    base = row * n_cols + cols
    x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + base, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    mean_sq = tl.sum(h * h, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    y = h * rstd * w
    tl.store(y_ptr + base, y.to(y_ptr.dtype.element_ty), mask=mask)


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor,
                      weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused (x + residual) -> RMSNorm in one read pass (saves one HBM round-trip)."""
    assert x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()
    assert x.shape == residual.shape and x.shape[-1] == weight.numel()
    x2 = x.reshape(-1, x.shape[-1])
    r2 = residual.reshape(-1, residual.shape[-1])
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(x2.shape[1])
    _fused_add_rmsnorm_kernel[(x2.shape[0],)](x2, r2, weight, y, x2.shape[1], eps, BLOCK=BLOCK)
    return y.reshape_as(x)


# ---------------------------------------------------------------- INT8 per-token dequant
@triton.jit
def _dequant_int8_kernel(x_ptr, scale_ptr, y_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0).to(tl.float32)
    s = tl.load(scale_ptr + row).to(tl.float32)
    tl.store(y_ptr + row * n_cols + cols, (x * s).to(y_ptr.dtype.element_ty), mask=mask)


def dequant_int8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Per-token (row-wise) INT8 -> fp16/bf16/fp32 dequantization."""
    assert x.dtype == torch.int8 and x.is_contiguous() and scale.is_contiguous()
    assert scale.numel() == x.shape[0]
    y = torch.empty(x.shape, device=x.device, dtype=torch.float16)
    x2 = x.reshape(x.shape[0], -1)
    y2 = y.reshape(x.shape[0], -1)
    BLOCK = triton.next_power_of_2(x2.shape[1])
    _dequant_int8_kernel[(x2.shape[0],)](x2, scale, y2, x2.shape[1], BLOCK=BLOCK)
    return y


# ---------------------------------------------------------------- FlashAttention-2 forward
@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, O,
    stride_qb, stride_qh, stride_qm, stride_qk,
    stride_kb, stride_kh, stride_kn, stride_kk,
    stride_vb, stride_vh, stride_vn, stride_vk,
    stride_ob, stride_oh, stride_om, stride_ok,
    seq_len, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # grid = (cdiv(seq_len, BLOCK_M), batch * heads)
    start_m = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    # caller passes contiguous [B,H,T,D]; linear bh index works via stride_h = T*D
    q_ptrs = Q + bh * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    q = tl.load(q_ptrs, mask=offs_m[:, None] < seq_len, other=0.0)
    hi = tl.minimum(start_m + BLOCK_M, seq_len) if CAUSAL else seq_len
    for start_n in range(0, hi, BLOCK_N):
        n_idx = start_n + offs_n
        k_ptrs = K + bh * stride_kh + n_idx[:, None] * stride_kn + offs_d[None, :] * stride_kk
        v_ptrs = V + bh * stride_vh + n_idx[:, None] * stride_vn + offs_d[None, :] * stride_vk
        k = tl.load(k_ptrs, mask=(n_idx[:, None] < seq_len), other=0.0)
        v = tl.load(v_ptrs, mask=(n_idx[:, None] < seq_len), other=0.0)
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
        qk = tl.where(n_idx[None, :] < seq_len, qk, -float("inf"))
        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= n_idx[None, :], qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        # avoid -inf - -inf NaN for fully masked rows
        m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        m_i = m_new
    o = acc / l_i[:, None]
    o_ptrs = O + bh * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, o.to(O.dtype.element_ty), mask=offs_m[:, None] < seq_len)


def flash_attn_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       causal: bool = True, block_m: int = 16, block_n: int = 16) -> torch.Tensor:
    """FlashAttention-2 style forward (tiled online softmax).

    q/k/v: [B, H, T, D] contiguous, same dtype (fp16/bf16/fp32).
    """
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    B, H, T, D = q.shape
    assert k.shape == v.shape == q.shape and D in (16, 32, 64, 128)
    o = torch.empty_like(q)
    sm_scale = (1.0 / (D ** 0.5))
    grid = (triton.cdiv(T, block_m), B * H)
    _flash_attn_fwd_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        T, sm_scale,
        BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=D, CAUSAL=causal,
    )
    return o
