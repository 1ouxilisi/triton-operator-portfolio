# Triton 算子作品集（RMSNorm / Softmax / RoPE / SwiGLU）

> 张鸿鑫（欧西）· 2026-12 · 独立完成
> 目标：用可复跑、可核验的代码与数据，展示 Transformer 常用算子的 kernel 实现、数值对齐与性能分析能力。

## 一句话

用 Triton 写了 4 个 LLM 高频算子（RMSNorm / Softmax / RoPE / SwiGLU）的单 pass/寄存器内归约实现；
在**无 GPU 的 4 vCPU 虚机**上用 Triton 解释器完成 **14/14 组数值对齐测试**，并写了 C++/OpenMP CPU 对照 kernel 与 GPU 基准脚本（bench_gpu.py，待 GPU 机器运行）。

## 目录结构

```
kernels/triton_ops.py        # 4 个 Triton kernel + Python wrapper
tests/test_correctness.py    # vs PyTorch：数值对齐测试，输出 results/correctness.json
bench/cpu_kernels.cpp        # C++17 + OpenMP CPU 对照 kernel（RMSNorm / Softmax / SwiGLU）
bench/bench_torch_cpu.py     # PyTorch CPU eager 同机对照
bench/bench_gpu.py           # GPU 性能基准（Triton vs PyTorch，需 NVIDIA GPU）
results/                     # 实测数据（JSON）与图表
docs/                        # 作品集 PDF
```

## 算子设计要点

| 算子 | 网格 / 并行 | 关键点 |
|---|---|---|
| RMSNorm | 每行 1 个 program，`BLOCK=next_pow2(N)` | 寄存器内一次 `sum(x*x)` 归约；fp32 累加、fp16 输入输出；mask 处理非 2 次幂列数；权重沿列加载一次 |
| Softmax | 每行 1 个 program | `max` 减除保证数值稳定；单次读、单次写；测试含 `logits×50` 极端值域 |
| RoPE | `grid=(B*T*H, cdiv(D/2, BLOCK))`，BLOCK≤128 | half-split 布局，一次读 `x0/x1`、一次写回；支持 `[T,H,D]`、`[B,T,H,D]` 及非 2 次幂 head_dim（D=96 掩码测试） |
| SwiGLU | 展平 1D，`BLOCK=1024` | `silu(gate)*up` 融合为 1 个 elementwise kernel，省掉 `silu` 中间张量读写 |

## 数值正确性（实测，2026-12-22，无 GPU 环境）

运行：`TRITON_INTERPRET=1 python3 tests/test_correctness.py`
环境：Triton 3.9.0 / PyTorch 2.15.0+cpu / AMD EPYC 9Y24 4 vCPU

- **14 / 14 全部通过**（fp32 容差 `atol=1e-5, rtol=1e-4`；fp16 RMSNorm `atol=rtol=3e-3`）
- 最大绝对误差：RMSNorm `9.54e-7`（7×1536，fp32 归约顺序差异）、Softmax `1.19e-7`（×50 稳定测试）、RoPE `0`（精确一致）、SwiGLU `9.54e-7`
- 覆盖：非 2 次幂列数 1536/1000、长列 4096、fp16、3D/4D 输入、D=96 的 RoPE

> 说明：本机无 CUDA GPU，正确性通过 Triton 官方解释器模式（`TRITON_INTERPRET=1`）在 CPU 上逐指令执行 kernel 验证；同一份 kernel 代码在有 GPU 时无需修改即可走真实编译。

## 性能实测（CPU 对照，4 vCPU / 4096×4096 fp32）

| 算子 | 字节/元素 | C++ OpenMP 中位耗时 | 有效带宽 |
|---|---|---|---|
| rmsnorm | 8 B | 5.58 ms | 24.1 GB/s |
| softmax | 8 B | 22.10 ms | 6.1 GB/s |
| swiglu | 12 B | 19.15 ms | 10.5 GB/s |

- 编译：`g++ -O3 -march=native -fopenmp`，warmup 3 次、测 15 次取中位数
- 同机 PyTorch CPU eager 对照（`bench/bench_torch_cpu.py`）：rmsnorm 250.1 ms / softmax 80.3 ms / swiglu 168.2 ms（该容器内 MKL 实现偏慢，仅作同机参考）
- 结论：三个算子都是典型 memory-bound——RMSNorm 读 4B+写 4B 仅需 2 次全局内存访问；softmax 的 `exp` 使其受限于 SFU/指令吞吐；SwiGLU 融合后比“silu 中间张量再乘”少 8B/元素 的显存流量
- **GPU 性能**：`bench/bench_gpu.py` 已就绪（T4/A100/4090 可直接跑，fp16，Triton `do_bench` 对照 PyTorch eager，输出 `results/gpu_bench.json`）；本机无 GPU 未跑，不编造数据

## 复现

```bash
pip install torch triton
TRITON_INTERPRET=1 python3 tests/test_correctness.py   # 14/14
g++ -O3 -march=native -fopenmp -std=c++17 bench/cpu_kernels.cpp -o bench/cpu_kernels
OMP_NUM_THREADS=4 bench/cpu_kernels results/cpp_cpu_bench.json
python3 bench/bench_torch_cpu.py
python3 bench/bench_gpu.py        # 需 CUDA GPU
```

## 边界与诚实声明

- 本人没有企业 GPU 算子研发经历，这个仓库是个人自拟的算子练习作品，用于公开核验 kernel 实现与数值对齐流程；
- 所有性能数字均为本机实测或脚本就绪状态，未做任何虚构；
- 后续计划：在租赁 GPU（T4/A100）上跑 `bench_gpu.py` 补充真实 GPU 数据，并增加 FlashAttention-2 前向 / INT8 反量化等 kernel。