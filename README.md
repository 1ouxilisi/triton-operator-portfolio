# Triton 算子作品集（RMSNorm / Softmax / RoPE / SwiGLU / Fused Add+RMSNorm / INT8 Dequant / FlashAttention-2）

> 张鸿鑫（欧西）· 2026-12 · 独立完成
> 目标：用可复跑、可核验的代码与数据，展示 Transformer 常用算子的 kernel 实现、数值对齐与性能分析能力。

## 一句话

用 Triton 写了 **7 个 LLM 高频算子**（4 个基础算子 + 融合残差 RMSNorm + INT8 反量化 + FlashAttention-2 前向）；
在**无 GPU 的 4 vCPU 虚机**上用 Triton 解释器完成 **21/21 组数值对齐测试**，并写了 C++/OpenMP CPU 对照 kernel 与 GPU 基准脚本（`bench_gpu.py` + Colab T4 一键 notebook，待 GPU 机器运行）。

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

## 数值正确性（实测，2026-12-22，无 GPU 环境）

运行：`TRITON_INTERPRET=1 python3 tests/test_correctness.py`
环境：Triton 3.9.0 / PyTorch 2.15.0+cpu / AMD EPYC 9Y24 4 vCPU

- **21 / 21 全部通过**（fp32 容差 `atol=1e-5, rtol=1e-4`；fp16 RMSNorm `atol=rtol=3e-3`）
- 覆盖：非 2 次幂列数 1536/1000、长列 4096、fp16、3D/4D 输入、D=96 的 RoPE、causal / non-causal FlashAttention（T=48/32/20，D=32/16）
- 代表性最大绝对误差：RMSNorm `9.54e-7`、Softmax `1.19e-7`（×50 稳定测试）、RoPE `0`、SwiGLU `9.54e-7`、Fused Add+RMSNorm `9.54e-7`、INT8 Dequant `0`（FP16 精确一致）、FlashAttention `3.58e-7`

> 说明：本机无 CUDA GPU，正确性通过 Triton 官方解释器模式（`TRITON_INTERPRET=1`）在 CPU 上逐指令执行 kernel 验证；同一份 kernel 代码在有 GPU 时无需修改即可走真实编译。

## 性能实测（CPU 对照，4 vCPU / 4096×4096 fp32）

| 算子 | 字节/元素 | C++ OpenMP 中位耗时 | 有效带宽 |
|---|---|---|---|
| rmsnorm | 8 B | 5.58 ms | 24.1 GB/s |
| softmax | 8 B | 22.10 ms | 6.1 GB/s |
| swiglu | 12 B | 19.15 ms | 10.5 GB/s |

- 编译：`g++ -O3 -march=native -fopenmp`，warmup 3 次、测 15 次取中位数
- 同机 PyTorch CPU eager 对照（`bench/bench_torch_cpu.py`）：rmsnorm 250.1 ms / softmax 80.3 ms / swiglu 168.2 ms（该容器内 MKL 实现偏慢，仅作同机参考）
- **GPU 性能**：`bench/bench_gpu.py` 已覆盖 7 个算子（fp16；FlashAttention 用 causal 2048×32×128 算 TFLOPS），`bench/colab_gpu_bench.ipynb` 可在免费 Colab T4 上一键跑；本机无 GPU 未跑，不编造数据

## 复现

```bash
pip install torch triton
TRITON_INTERPRET=1 python3 tests/test_correctness.py   # 21/21
g++ -O3 -march=native -fopenmp -std=c++17 bench/cpu_kernels.cpp -o bench/cpu_kernels
OMP_NUM_THREADS=4 bench/cpu_kernels results/cpp_cpu_bench.json
python3 bench/bench_torch_cpu.py
python3 bench/bench_gpu.py        # 需 CUDA GPU；或直接打开 bench/colab_gpu_bench.ipynb
```

## 边界与诚实声明

- 本人没有企业 GPU 算子研发经历，这个仓库是个人自拟的算子练习作品，用于公开核验 kernel 实现与数值对齐流程；
- 所有性能数字均为本机实测或脚本就绪状态，未做任何虚构；
- 后续计划：在 GPU（T4/A100）上跑 `bench_gpu.py` 补充真实 GPU 数据；增加 Triton autotune 消融、FlashAttention 反向与 KV Cache paged attention kernel。
