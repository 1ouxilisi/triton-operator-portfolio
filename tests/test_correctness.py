"""数值正确性测试：Triton 算子 vs PyTorch 参考实现。

无 GPU 时自动启用 TRITON_INTERPRET=1 在 CPU 上解释执行 kernel；
有 GPU 时走真实编译（无需修改代码）。
输出 results/correctness.json 供报告/作品集引用。
"""
import os
import sys
import json
import time

if not (hasattr(os, "environ")):  # pragma: no cover
    pass
# 无 CUDA 时在 import triton 之前开启解释器模式
try:
    import torch
    _has_cuda = torch.cuda.is_available()
except Exception:
    _has_cuda = False
if not _has_cuda:
    os.environ.setdefault("TRITON_INTERPRET", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kernels.triton_ops import (rmsnorm, softmax, apply_rope, swiglu,  # noqa: E402
                               fused_add_rmsnorm, dequant_int8, flash_attn_forward)

torch.manual_seed(0)
RESULTS = []


def record(name, shape, dtype, ref, out, atol=1e-5, rtol=1e-4, note=""):
    diff = (out - ref).abs()
    max_abs = diff.max().item()
    denom = ref.abs().max().item() + 1e-12
    max_rel = max_abs / denom
    ok = torch.allclose(out, ref, atol=atol, rtol=rtol) and not torch.isnan(out).any()
    RESULTS.append({
        "op": name, "shape": list(shape), "dtype": str(dtype),
        "max_abs_err": round(max_abs, 9), "max_rel_err": round(max_rel, 9),
        "atol": atol, "rtol": rtol, "passed": bool(ok), "note": note,
    })
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<10} {str(tuple(shape)):<18} {str(dtype):<14} "
          f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} {note}")


def torch_rmsnorm(x, w, eps=1e-6):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rstd * w.float()).to(x.dtype)


def torch_rope(x, cos, sin):
    D = x.shape[-1]
    half = D // 2
    x0, x1 = x[..., :half].float(), x[..., half:].float()
    if x.dim() == 4:
        B, T, H, _ = x.shape
        c = cos.float().view(1, T, 1, half)
        s = sin.float().view(1, T, 1, half)
    else:
        T = x.shape[0]
        c = cos.float().view(T, 1, half)
        s = sin.float().view(T, 1, half)
    o0 = x0 * c - x1 * s
    o1 = x0 * s + x1 * c
    return torch.cat([o0, o1], dim=-1).to(x.dtype)


def main():
    t0 = time.time()
    if _has_cuda:
        torch.set_default_device("cuda")
    # ---- RMSNorm
    for shape in [(1, 128), (4, 512), (7, 1536), (3, 4096)]:
        x = torch.randn(*shape)
        w = torch.randn(shape[-1])
        record("rmsnorm", shape, "float32", torch_rmsnorm(x, w), rmsnorm(x, w, 1e-6))
    # RMSNorm 半精度（模拟 LLM 推理）
    x = torch.randn(4, 1024, dtype=torch.float16)
    w = torch.randn(1024, dtype=torch.float16)
    record("rmsnorm", (4, 1024), "float16", torch_rmsnorm(x, w), rmsnorm(x, w, 1e-6),
           atol=3e-3, rtol=3e-3)

    # ---- Softmax
    for shape in [(1, 128), (5, 1024), (3, 4096)]:
        x = torch.randn(*shape)
        record("softmax", shape, "float32", torch.softmax(x, dim=-1), softmax(x))
    x = torch.randn(8, 1024) * 50.0  # 大值域，验证 max 减除的数值稳定
    record("softmax", (8, 1024), "float32", torch.softmax(x, dim=-1), softmax(x),
           note="logits*50 (stability)")

    # ---- RoPE
    for desc, x, cos, sin in [
        ("3D T=32 H=4 D=64", torch.randn(32, 4, 64),
         torch.randn(32, 32), torch.randn(32, 32)),
        ("4D B=2 T=16 H=4 D=64", torch.randn(2, 16, 4, 64),
         torch.randn(16, 32), torch.randn(16, 32)),
        ("3D T=16 H=2 D=96", torch.randn(16, 2, 96),
         torch.randn(16, 48), torch.randn(16, 48)),
    ]:
        # normalize cos/sin to unit-circle like real RoPE
        cos = cos / torch.sqrt(cos ** 2 + sin ** 2 + 1e-8)
        sin = sin / torch.sqrt(cos ** 2 + sin ** 2 + 1e-8)
        ref = torch_rope(x, cos, sin)
        out = apply_rope(x, cos, sin)
        record("rope", x.shape, "float32", ref, out, note=desc)

    # ---- SwiGLU
    for shape in [(16, 64), (33, 1000)]:
        g = torch.randn(*shape)
        u = torch.randn(*shape)
        ref = torch.nn.functional.silu(g) * u
        record("swiglu", shape, "float32", ref, swiglu(g, u))

    # ---- Fused Add + RMSNorm
    for shape in [(4, 512), (7, 1536)]:
        x = torch.randn(*shape)
        r = torch.randn(*shape)
        w = torch.randn(shape[-1])
        ref = torch_rmsnorm(x + r, w)
        record("add_rmsnorm", shape, "float32", ref, fused_add_rmsnorm(x, r, w), note="fused residual+rmsnorm")

    # ---- INT8 per-token dequant
    for shape in [(4, 512), (5, 1536)]:
        xi = torch.randint(-128, 127, shape, dtype=torch.int8)
        sc = torch.rand(shape[0]) * 0.05 + 0.01
        ref = (xi.float() * sc[:, None]).to(torch.float16)
        out = dequant_int8(xi, sc)
        record("dequant_i8", shape, "int8->fp16", ref, out, atol=0, rtol=0)

    # ---- FlashAttention-2 forward
    torch.manual_seed(7)
    for desc, (B, H, T, D, causal) in [
        ("B1 H2 T48 D32 causal", (1, 2, 48, 32, True)),
        ("B1 H2 T32 D32 non-causal", (1, 2, 32, 32, False)),
        ("B2 H1 T20 D16 causal", (2, 1, 20, 16, True)),
    ]:
        q = torch.randn(B, H, T, D)
        k = torch.randn(B, H, T, D)
        v = torch.randn(B, H, T, D)
        out = flash_attn_forward(q, k, v, causal=causal, block_m=16, block_n=16)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
        record("flash_attn", (B, H, T, D), "float32", ref, out, note=desc)

    elapsed = round(time.time() - t0, 2)
    passed = sum(r["passed"] for r in RESULTS)
    total = len(RESULTS)
    out = {
        "device": "CUDA" if _has_cuda else "CPU (TRITON_INTERPRET=1)",
        "triton_version": __import__("triton").__version__,
        "torch_version": torch.__version__,
        "total": total, "passed": passed, "elapsed_sec": elapsed,
        "cases": RESULTS,
    }
    out_path = os.path.join(ROOT, "results", "correctness.json")
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n{passed}/{total} passed in {elapsed}s -> {out_path}")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()