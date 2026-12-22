# Triton 算子作品集（RMSNorm / Softmax / RoPE / SwiGLU / Fused Add+RMSNorm / INT8 Dequant / FlashAttention-2）

> 张鸿鑫（欧西）· 2026-12 · 独立完成
> 目标：用可复跑、可核验的代码与数据，展示 Transformer 常用算子的 kernel 实现、数值对齐与性能分析能力。

## 一句话

用 Triton 写了 **7 个 LLM 高频算子**（4 个基础算子 + 融合残差 RMSNorm + INT8 反量化 + FlashAttention-2 前向）；
在 **RTX 5060 Laptop GPU（8GB，CUDA 12.8 / PyTorch 2.11 / Triton 3.9）** 上真实编译并通过 **21/21 组数值对齐测试**，同时完成 7 个算子的真 GPU 性能实测（`results/gpu_bench.json`）；另附 4 vCPU 虚机上的 Triton 解释器验证与 C++/OpenMP CPU 对照。

## 目录结构

```
kernels/triton_ops.py              # 7 个 Triton kernel + Python wrapper
tests/test_correctness.py          # vs PyTorch：21 组数值对齐测试 -> results/correctness.json
bench/cpu_kernels.cpp              # C++17 + OpenMP CPU 对照 kernel（RMSNorm / Softmax / SwiGLU）
bench/bench_torch_cpu.py           # PyTorch CPU eager 同机对照
bench/bench_gpu.py                 # GPU 性能基准（Triton vs PyTorch，需 NVIDIA GPU）
bench/colab_gpu_bench.ipynb        # Colab T4 一键跑 GPU 基准
results/                           # 实测数据（JSON）与图表
docs/                              # 作品集 PDF
```

## 算子设计要点

| 算子 | 网格 / 并行 | 关键点 |
|---|---|---|
| RMSNorm | 每行 1 个 program，`BLOCK=next_pow2(N)` | 寄存器内一次 `sum(x*x)` 归约；fp32 累加、fp16 I/O；mask 处理非 2 次幂列数 |
| Softmax | 每行 1 个 program | `max` 减除保证数值稳定；单次读、单次写；测试含 `logits×50` 极端值域 |
| RoPE | `grid=(B*T*H, cdiv(D/2, 128))` | half-split 布局，一次读 x0/x1、一次写回；支持 3D/4D 与非 2 次幂 head_dim（D=96 掩码测试） |
| SwiGLU | 展平 1D，`BLOCK=1024` | `silu(gate)*up` 融合成一个 elementwise kernel，省去 silu 中间张量读写 |
| Fused Add+RMSNorm | 每行 1 个 program | 把 `x + residual` 与 RMSNorm 融合成单次读：省一次残差结果的 HBM 往返（6 B/元素 读 4 写 2） |
| INT8 Dequant | 每行 1 个 program | per-token scale，INT8→FP16；读 1B + 写 2B，服务量化推理 |
| FlashAttention-2 前向 | `grid=(cdiv(T,BM), B*H)` | 分块 + online softmax（m_i/l_i/acc 在寄存器），支持 causal 与任意 T；不落 T×T 注意力矩阵 |

## 数值正确性（实测，2026-12-22，RTX 5060 Laptop GPU 真机编译）

运行：`.venv/Scripts/python tests/test_correctness.py`（无 CUDA 时自动退回 `TRITON_INTERPRET=1`）
环境：NVIDIA GeForce RTX 5060 Laptop GPU / Triton 3.9.0 / PyTorch 2.11.0+cu128 / Python 3.13

- **21 / 21 全部通过**（fp32 容差 `atol=1e-5, rtol=1e-4`；fp16 RMSNorm `atol=rtol=3e-3`）
- 覆盖：非 2 次幂列数 1536/1000、长列 4096、fp16、3D/4D 输入、D=96 的 RoPE、causal / non-causal FlashAttention（T=48/32/20，D=32/16）
- 代表性最大绝对误差：RMSNorm `9.54e-7`、Softmax `5.96e-8`（×50 稳定测试）、RoPE `2.38e-7`、SwiGLU `9.54e-7`、Fused Add+RMSNorm `9.54e-7`、INT8 Dequant `0`（FP16 精确一致）、FlashAttention `9.54e-7`
- 真机调试记录：FlashAttention fp32 的 `tl.dot` 在消费级 GPU 默认走 TF32，首轮最大误差 `1.8e-3` 未过 `1e-5` 容差；显式改为 `input_precision="ieee"` 后三组用例最大误差降到 `≤9.54e-7`。

## 性能实测（CPU 对照，4 vCPU / 4096×4096 fp32）

| 算子 | 字节/元素 | C++ OpenMP 中位耗时 | 有效带宽 |
|---|---|---|---|
| rmsnorm | 8 B | 5.58 ms | 24.1 GB/s |
| softmax | 8 B | 22.10 ms | 6.1 GB/s |
| swiglu | 12 B | 19.15 ms | 10.5 GB/s |

- 编译：`g++ -O3 -march=native -fopenmp`，warmup 3 次、测 15 次取中位数
- 同机 PyTorch CPU eager 对照（`bench/bench_torch_cpu.py`）：rmsnorm 250.1 ms / softmax 80.3 ms / swiglu 168.2 ms（该容器内 MKL 实现偏慢，仅作同机参考）
## 性能实测（GPU，RTX 5060 Laptop 8GB / fp16，Triton vs PyTorch eager）

运行：`python bench/bench_gpu.py`（warmup 25 / rep 100；FlashAttention warmup 10 / rep 50），原始数据见 `results/gpu_bench.json`。

| 算子 | 形状 | Triton | PyTorch | 加速比 | 有效带宽 / 算力 |
|---|---|---|---|---|---|
| RMSNorm | 4096×4096 | 0.2499 ms | 0.2632 ms | 1.05× | 268.6 GB/s |
| RMSNorm | 8192×4096 | 0.5118 ms | 0.4376 ms | 0.86× | 262.3 GB/s |
| Softmax | 4096×4096 | 0.2569 ms | 1.2844 ms | 5.00× | 261.2 GB/s |
| Softmax | 4096×8192 | 0.5131 ms | 2.0806 ms | 4.06× | 261.6 GB/s |
| RoPE | 2048×32×128 | 0.2220 ms | 1.3925 ms | 6.27× | 151.1 GB/s |
| SwiGLU | 8192×14336 | 2.6322 ms | 14.3844 ms | 5.46× | 267.7 GB/s |
| Fused Add+RMSNorm | 4096×4096 | 0.3835 ms | 3.6452 ms | 9.51× | 262.5 GB/s |
| Fused Add+RMSNorm | 8192×4096 | 0.7579 ms | 5.9921 ms | 7.91× | 265.7 GB/s |
| INT8→FP16 Dequant | 4096×4096 | 0.1998 ms | 1.2470 ms | 6.24× | 251.9 GB/s |
| INT8→FP16 Dequant | 8192×4096 | 0.3976 ms | 2.4814 ms | 6.24× | 253.2 GB/s |
| FlashAttention-2 fwd (causal) | 1×32×2048×128 | 1.5539 ms | 2.7470 ms | 1.77× | 22.1 TFLOPS |

读数说明：内存受限算子有效带宽稳定在 ~252–269 GB/s（约达该卡理论带宽的 70%）；RMSNorm 8192×4096 一组 Triton 0.86× 略慢于 PyTorch（其内置实现更贴硬件），如实保留；FlashAttention 为本项目手写基础分块版（BLOCK_M=BLOCK_N=64、未做 autotune / warp 级流水），1.77× 仅相对 PyTorch SDPA，仍有调优空间。

## 复现

```bash
python -m venv .venv && .venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install triton-windows==3.9.0.post30 numpy   # Windows；Linux 用 triton
.venv/Scripts/python tests/test_correctness.py       # 真 GPU 编译，21/21 -> results/correctness.json
.venv/Scripts/python bench/bench_gpu.py              # 真 GPU 基准 -> results/gpu_bench.json
# 无 GPU 环境：TRITON_INTERPRET=1 python3 tests/test_correctness.py
g++ -O3 -march=native -fopenmp -std=c++17 bench/cpu_kernels.cpp -o bench/cpu_kernels
OMP_NUM_THREADS=4 bench/cpu_kernels results/cpp_cpu_bench.json
python3 bench/bench_torch_cpu.py
```

## 边界与诚实声明

- 本人没有企业 GPU 算子研发经历，这个仓库是个人自拟的算子练习作品，用于公开核验 kernel 实现与数值对齐流程；
- 所有性能数字均为本机实测（RTX 5060 Laptop 8GB 或 4 vCPU 虚机），未做任何虚构；
- 后续计划：增加 Triton autotune 消融、FlashAttention 反向与 KV Cache paged attention kernel，优化 FlashAttention 分块/流水。
