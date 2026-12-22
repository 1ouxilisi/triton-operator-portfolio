"""GPU 性能基准（需真实 NVIDIA GPU）：Triton Fused Kernel vs PyTorch Eager.

运行环境：CUDA GPU，例如 T4 / A100 / RTX 4090。
  python bench/bench_gpu.py
输出：results/gpu_bench.json（本机无 GPU 时不会生成）
"""
import json
import os
import sys

import torch
import triton
import triton.language as tl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kernels.triton_ops import (rmsnorm, softmax, apply_rope, swiglu,  # noqa: E402
                               fused_add_rmsnorm, dequant_int8, flash_attn_forward)


def bench(fn, warmup=25, rep=100):
    return triton.testing.do_bench(fn, warmup=warmup, rep=rep)


@triton.jit
def _torch_rms_out(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def main():
    if not torch.cuda.is_available():
        print("未检测到 CUDA GPU：跳过真实性能测试。数值正确性请见 tests/test_correctness.py。")
        return
    torch.manual_seed(0)
    name = torch.cuda.get_device_name(0)
    print("GPU:", name)
    cases = []

    def add(op, shape, dtype_s, bytes_per_elem, ms_triton, ms_torch):
        elems = 1
        for s in shape:
            elems *= s
        gbps = elems * bytes_per_elem / (ms_triton * 1e6)
        cases.append({"op": op, "shape": list(shape), "dtype": dtype_s,
                      "triton_ms": round(ms_triton, 4), "torch_ms": round(ms_torch, 4),
                      "speedup": round(ms_torch / ms_triton, 3),
                      "triton_eff_gbps": round(gbps, 1)})
        print(f"{op:<9} {str(shape):<20} {dtype_s:<8} triton={ms_triton:.4f} ms "
              f"torch={ms_torch:.4f} ms  x{ms_torch/ms_triton:.2f}  {gbps:.0f} GB/s")

    for shape in [(4096, 4096), (8192, 4096)]:
        x = torch.randn(*shape, device="cuda", dtype=torch.float16)
        w = torch.randn(shape[-1], device="cuda", dtype=torch.float16)
        mt = bench(lambda: rmsnorm(x, w))
        mp = bench(lambda: torch.nn.functional.rms_norm(x, (shape[-1],), w, 1e-6))
        add("rmsnorm", shape, "fp16", 4.0, mt, mp)

    for shape in [(4096, 4096), (4096, 8192)]:
        x = torch.randn(*shape, device="cuda", dtype=torch.float16)
        mt = bench(lambda: softmax(x))
        mp = bench(lambda: torch.softmax(x.float(), dim=-1).to(x.dtype))
        add("softmax", shape, "fp16", 4.0, mt, mp)

    T, H, D = 2048, 32, 128
    x = torch.randn(T, H, D, device="cuda", dtype=torch.float16)
    cos = torch.randn(T, D // 2, device="cuda", dtype=torch.float16)
    sin = torch.randn(T, D // 2, device="cuda", dtype=torch.float16)

    def torch_rope():
        half = D // 2
        x0, x1 = x[..., :half].float(), x[..., half:].float()
        c, s = cos.float()[:, None, :], sin.float()[:, None, :]
        return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).to(x.dtype)

    add("rope", [T, H, D], "fp16", 4.0, bench(lambda: apply_rope(x, cos, sin)), bench(torch_rope))

    for shape in [(8192, 14336)]:
        g = torch.randn(*shape, device="cuda", dtype=torch.float16)
        u = torch.randn(*shape, device="cuda", dtype=torch.float16)
        mt = bench(lambda: swiglu(g, u))
        mp = bench(lambda: torch.nn.functional.silu(g.float()) * u.float())
        add("swiglu", shape, "fp16", 6.0, mt, mp)


    # ---- Fused add + RMSNorm
    for shape in [(4096, 4096), (8192, 4096)]:
        x = torch.randn(*shape, device="cuda", dtype=torch.float16)
        r = torch.randn(*shape, device="cuda", dtype=torch.float16)
        w = torch.randn(shape[-1], device="cuda", dtype=torch.float16)
        mt = bench(lambda: fused_add_rmsnorm(x, r, w))
        def torch_add_rms():
            h = (x.float() + r.float())
            return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)
        mp = bench(torch_add_rms)
        add("add_rmsnorm", shape, "fp16", 6.0, mt, mp)

    # ---- INT8 per-token dequant -> fp16
    for shape in [(4096, 4096), (8192, 4096)]:
        xi = torch.randint(-128, 127, shape, device="cuda", dtype=torch.int8)
        sc = torch.rand(shape[0], device="cuda")
        mt = bench(lambda: dequant_int8(xi, sc))
        mp = bench(lambda: (xi.float() * sc[:, None]).to(torch.float16))
        add("dequant_i8", shape, "int8->fp16", 3.0, mt, mp)

    # ---- FlashAttention-2 forward (fp16)
    from torch.nn.functional import scaled_dot_product_attention
    B, H, T, D = 1, 32, 2048, 128
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
    mt = bench(lambda: flash_attn_forward(q, k, v, causal=True, block_m=64, block_n=64), warmup=10, rep=50)
    mp = bench(lambda: scaled_dot_product_attention(q, k, v, is_causal=True), warmup=10, rep=50)
    flops = 4.0 * B * H * T * T * D * 0.5  # causal: half of full
    tflops = flops / (mt * 1e9)
    cases.append({"op": "flash_attn_fwd", "shape": [B, H, T, D], "dtype": "fp16",
                  "triton_ms": round(mt, 4), "torch_ms": round(mp, 4),
                  "speedup": round(mp / mt, 3), "triton_eff_gbps": round(tflops, 1),
                  "note": "causal; triton_eff_gbps column = achieved TFLOPS"})
    print(f"flash_attn_fwd {B}x{H}x{T}x{D} fp16 causal triton={mt:.4f} ms torch={mp:.4f} ms "
          f"x{mp/mt:.2f}  {tflops:.1f} TFLOPS")

    out = {"gpu": name, "cases": cases}
    path = os.path.join(ROOT, "results", "gpu_bench.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved ->", path)


if __name__ == "__main__":
    main()