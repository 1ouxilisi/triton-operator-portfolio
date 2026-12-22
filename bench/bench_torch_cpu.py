"""PyTorch CPU eager 基线：与 CPU OpenMP 手写 kernel 同形状、同线程数对照。"""
import json
import os
import statistics
import time
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = C = 4096
torch.manual_seed(0)
x = torch.randn(R, C)
w = torch.randn(C)
up = torch.randn(R, C)


def bench(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), min(ts)


def rms_ref():
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (C,), w, 1e-6)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w


cases = []
for name, fn, bpe in [
    ("rmsnorm", rms_ref, 8.0),
    ("softmax", lambda: torch.softmax(x, dim=-1), 8.0),
    ("swiglu", lambda: F.silu(x) * up, 12.0),
]:
    med, mn = bench(fn)
    gbps = R * C * bpe / (med * 1e6)
    print(f"{name:<10} median={med:.3f} ms  min={mn:.3f} ms  eff_bw={gbps:.1f} GB/s")
    cases.append({"op": name, "elems": R * C, "median_ms": round(med, 3),
                  "min_ms": round(mn, 3), "eff_gbps": round(gbps, 1)})

out = {"threads": 4, "torch_version": torch.__version__, "cases": cases}
with open(os.path.join(ROOT, "results", "torch_cpu_bench.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)