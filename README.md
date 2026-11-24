# fastfood-infra

面向 NVIDIA RTX 3090（`sm_86`）和 RTX 4090（`sm_89`）的 CUDA 12.x / PyTorch 2.x Fastfood 随机特征 infra。默认且仅支持 FP32 输入，所有累加均为 FP32。不依赖 KeOps、Hopper-only 特性、Tensor Core、TMA、thread block cluster 或 distributed shared memory。

## 数学约定

令

```text
N = next_power_of_2(d),  K = D / N,  D % N == 0.
```

输入从 `d` 逻辑 zero-pad 到 `N`。CUDA kernel 直接读取 padding tail 为零，不物化 padded `X`。`H` 是未归一化、对称的 Walsh–Hadamard 算子，因此 `H H = N I`。

每个 Fastfood block 定义为：

```text
V_j = (1 / (sigma * sqrt(N))) S_j H G_j Pi_j H B_j,
V = [V_1; ...; V_K] ∈ R^(D x d),
Phi = sqrt(2/D) cos(X_pad @ V.T + bias).
```

算子严格按右到左作用。`Pi_params[j, n]` 是 zero-based source index：

```text
(Pi_j u)[n] = u[Pi_params[j, n]]
```

参数布局均按 block 连续：

- `B_params [K,N]`：uint8 的 0/1，分别表示 -1/+1；
- `Pi_params [K,N]`：int32 permutation；
- `G_params/S_params [K,N]`：FP32；
- `bias [D]`：FP32。

目标尺寸 `N=4096, K=16, D=65536` 的参数总量约 1.07 MiB。

### RBF scale 与随机参数

RBF 和 `sigma` 的关系明确固定为：

```text
k(x,z) = exp(-gamma ||x-z||^2) = exp(-||x-z||^2 / (2 sigma^2)),
sigma = 1/sqrt(2 gamma),
1/(sigma sqrt(N)) = sqrt(2 gamma/N).
```

因此结构投影近似标准 RFF Gaussian projection，其 scale 是 `sqrt(2 gamma)`，不是 `sqrt(gamma)` 或 `1/sqrt(d)`。输出使用 `sqrt(2/D)` 和 `bias ~ Uniform[0, 2*pi)`，符合 real-valued RFF convention。

参数使用局部、 seeded CPU RNG 生成，然后复制到目标设备，避免 GPU RNG 差异；同一 PyTorch 版本和 seed 下可复现。顺序为：

- `B`：独立随机 ±1；
- `G`：独立标准正态；
- `Pi`：独立均匀 permutation；
- `S = sqrt(ChiSquare(N)/N)`：独立 normalized-chi scaling，`E[S^2]=1`，大 N 时集中于 1；
- `bias`：独立 `Uniform[0,2*pi)`。

Fastfood 是结构化 Monte Carlo 近似，随机近似误差不是 CUDA correctness error。

## 支持范围与 API

- CUDA FWHT：2 次幂 `N ∈ [32,32768]`，独立输入 `[B,N]`；32768 点使用两个 16384 点局部 FWHT 和一次跨半区合并。
- transform/reduce/apply：`N ∈ [32,8192]`、`D=K*N`；主要优化目标是 `d=4096, D=65536`。
- 生产 API 只接受 CUDA FP32；CPU tensor、FP64/FP16/BF16、错误 shape 和 device mismatch 会明确报错，不静默 cast。
- 非连续输入会先 `.contiguous()`；`d` 非 4 倍数或指针非 16-byte 对齐时使用安全 scalar load。
- `D % N != 0` 在参数生成时直接报错。
- PyTorch reference 支持 CPU FP32，dense matrix reference 仅用于小规模测试。

```python
import torch
from fastfood import (
    make_rbf_fastfood_params,
    fastfood_transform,
    fastfood_reduce,
    fastfood_apply,
    fastfood_rbf_features,
    exact_rbf_matvec,
    save_params,
    load_params,
)

params = make_rbf_fastfood_params(
    d=4096, D=65536, gamma=0.01, seed=7, device="cuda"
)
X = torch.randn(256, 4096, device="cuda", dtype=torch.float32)
r = torch.randn(256, device="cuda")
g = torch.randn(65536, device="cuda")

Phi = fastfood_transform(X, params)       # [256,65536]，显式路径
reduce_result = fastfood_reduce(X, r, params)  # Phi.T @ r，不物化 Phi
apply_result = fastfood_apply(X, g, params)    # Phi @ g，不物化 Phi
assert fastfood_rbf_features(X, params).shape == (256, 65536)

save_params(params, "params.ff")
params = load_params("params.ff", device="cuda")
# params.save_params("params.ff") 也可使用

exact = exact_rbf_matvec(X, X, r, gamma=0.01)  # 默认 128×128 Gram tile
```

`FastfoodParams` 包含 `d/N/D/K/gamma/sigma` 以及上述五类 tensor，并提供 `projection_scale`、`output_scale` 和 `.to(device)`。

### 可选 autotune 参数

默认配置是本机 RTX 3090 实测最优组合：block-major、512 threads；reduce 使用一个 row/CTA。

```python
fastfood_transform(X, params, block_major=True, threads=512)
fastfood_apply(X, g, params, block_major=True, threads=512)
fastfood_reduce(X, r, params, rows_per_tile=1, threads=512)
```

`threads=0` 表示默认启发式，合法覆盖值为 32–1024 且是 32 的倍数。`rows_per_tile=0` 表示默认，亦可设 1/2/4。大 CTA 配小 N 的 apply 使用 warp-shuffle reduction，不会越过 shared workspace。

## CUDA 实现

- **FWHT**：不构造 Hadamard 矩阵；`float4` 内在寄存器完成 stride 1/2 两级，其余 stage 在 shared memory 中每次处理四个 butterfly，不在每个 stage 读写 global memory。
- **Block-major transform（默认）**：一次 launch，grid 为 `(B,K)`；每个 CTA 直接 sign-load 到 work，使用 `2N` shared floats。它比 row-major 重读 X，但在目标 batch 上并行度更高。
- **Row-major transform**：每个 CTA 循环全部 K；目标 N=4096/512 threads 时，每行 X 存在每线程 8 个寄存器中，也只需 `2N` shared floats，X 只读一次。其他配置使用通用 `3N` shared fallback。
- **Reduce**：默认 grid `(B,K)`，在线计算 feature 并 FP32 `atomicAdd` 到 `[D]`。2/4-row 配置在 shared 中先累加，复用已消费的 X buffer，不分配 Phi。
- **Apply**：block-major 只写 `[K,B]` partial，目标尺寸为 16 KiB，再用一个轻量 kernel 汇总为 `[B]`；row-major 在 CTA 内直接归约到 `[B]`。
- **Cosine**：所有正确性路径使用标准 `cosf`，构建不启用 `--use_fast_math`，不静默替换为 `__cosf`。
- **资源审计**：目标 register-X transform/apply 为 36/38 registers，`LOCAL:0`、`STACK:0`；最新 apply 的 warp reduction 不改变无 local spill 的结论。

## 编译与测试

要求 Python 3.10+、C++17、CUDA 12.x、PyTorch 2.x CUDA build。Windows 使用 Visual Studio 2022 C++ 工具链；Linux 使用 GCC。

```bash
python -m pip install -e . --no-build-isolation
pytest -q
# 查看 RBF 误差报告
pytest tests/test_rbf.py -q -s
```

也可显式 in-place 构建：

```bash
python setup.py build_ext --inplace
```

无论当前机器只有 3090 还是 4090，NVCC 都显式接收：

```text
-gencode arch=compute_86,code=sm_86
-gencode arch=compute_89,code=sm_89
```

检查两个 SASS target：

```bash
cuobjdump --list-elf fastfood/_C*.pyd        # Windows
cuobjdump --list-elf fastfood/_C*.so         # Linux
cuobjdump --dump-resource-usage fastfood/_C*.pyd
```

当前 61 项测试全部通过，覆盖 FWHT、dense transform、reduce/apply、RBF、非 2 次幂/非 4 倍数 d、非对齐/非连续输入、B=1/7/64/128/256、参数 round-trip、目标尺寸、错误行为、无 Phi 分配和重复调用无泄漏。fused 测试的临时分配峰值小于 1 MiB，而目标显式 Phi 为 16–64 MiB。

RBF synthetic 测试使用同一最大参数集的嵌套前缀，结果为：

| D | kernel relative L1 | Gram relative Frobenius | downstream matvec relative L2 |
|---:|---:|---:|---:|
| 512 | 0.042287 | 0.053152 | 0.045449 |
| 2048 | 0.024871 | 0.030898 | 0.024928 |
| 8192 | 0.018275 | 0.021997 | 0.012420 |

## Benchmark 与 autotune

```bash
python benchmarks/bench_fastfood.py \
  --d 4096 --D 65536 --batch-sizes 64 128 256 \
  --output benchmarks/results/rtx3090_b64_b128_b256.json

# 额外扫描 threads、rows_per_tile；transform/apply 的 loop order 始终分别 benchmark
python benchmarks/bench_fastfood.py --autotune
```

脚本强制 warmup ≥20、repeat ≥100，使用 CUDA events，参数和 dense projection 初始化均在计时之外，不在单次计时内调用 host synchronization，并禁用 TF32。输出包含 GPU、CC、d/D/B、dtype、median/mean/min、有效 GB/s、有效 GFLOP/s、是否物化 Phi 和 speedup。

`GB/s` 使用脚本中列出的 logical-global-bytes 模型，不包含参数读取和 cache 效果；它不是 ncu 实测 HBM bandwidth。Fastfood effective FLOP 模型包含两轮 FWHT 和六个 feature 操作，cosine 计为一个 effective FLOP。完整数值和模型元数据保存在输出 JSON 中。

### RTX 3090 实测结果

环境：RTX 3090/`sm_86`、CUDA toolkit 12.6、PyTorch 2.5.0+cu124、FP32。下表为 median µs；括号内是相对同一优化后显式 `fastfood_transform + matvec` 的 speedup。完整 mean/min/throughput 见 `benchmarks/results/rtx3090_b64_b128_b256.json`。

| B | FWHT | transform row | transform block | fused reduce | fused apply | dense-RFF GEMM | exact RBF |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8.19 | 228.35 | 90.27 | 94.21 (1.20×) | 98.30 (1.07×) | 1929.34 | 183.30 |
| 128 | 9.22 | 208.90 | 151.55 | 169.98 (1.30×) | 188.42 (1.12×) | 3333.12 | 197.65 |
| 256 | 21.50 | 449.54 | 320.62 | 347.14 (1.22×) | 353.28 (1.18×) | 6209.54 | 630.88 |

目标尺寸的 block transform 相对 dense-RFF GEMM speedup 为 21.37×/21.99×/19.37×。

### 未达目标与瓶颈归因

- **Roofline 目标尚未达到。** B256 的 X+Phi 最小流量约 68 MiB；按 3090 935 GB/s 估算下界约 73 µs，320.62 µs 是约 4.4× 下界，高于要求的 3–4×，也未达到 200–250 µs stretch goal。默认 block-major 为换取并行度会逻辑重读 X；row-major 虽只读一次 X，但实测更慢。
- **Fused 2× 目标尚未达到。** 当前 speedup 为 1.07–1.30×，不能称为达到 2×。B256 显式路径中 matvec 增量约 97–102 µs，而 fused 仍必须执行相同的两次 FWHT、permutation 和 cosine；即使 fused dot 完全免费，以当前 transform 时间计算的上限也只有约 1.30×。
- **已确认的事实**：上述 CUDA-event 延迟、无完整 Phi 分配、无 local-memory spill、双架构 cubin 和 dense/materialized speedup 均已验证。
- **尚未量化的硬件归因**：random permutation shared gather、shared exchange、cosine/SFU 和 atomic 各占多少，当前不能给出百分比。有效 bandwidth 低于理论峰值并不足以单独证明具体瓶颈。
- **Nsight Compute 阻塞**：本机 Nsight Compute 2024.3.2 对 `ncu --query-metrics` 也返回 127，交付脚本调用则报 `0xC0000409`，没有生成可信报告。因此没有填写 HBM/L2/shared throughput、SM/SFU utilization 或 occupancy 的虚构数值。这不是通过 `nvidia-smi` 推断的替代结论。
- **RTX 4090 未实测**：`sm_89` 编译和 cubin 已验证，但当前只有 RTX 3090，不能声称 4090 上测试或性能达标。

可复现 profile 命令：

```bash
python benchmarks/profile_fastfood.py \
  --op transform --batch 256 \
  --output benchmarks/results/ncu_transform_b256
# op 亦可为 fwht/transform_row/reduce/apply
```

该脚本请求 Nsight Compute full set，用于在 profiler 环境修复后采集 HBM、L2、shared、FP32/FMA、SFU、occupancy、register 和 spill。

后续优化顺序：先修复 ncu/驱动计数器环境；再针对 permutation bank conflict 和 shared layout 做 swizzle/分块实验；评估 reduce 的 deterministic split-reduction；在不牺牲正确性的前提下研究更高效的 warp/register FWHT。只有 profile 证明 FWHT 仍是主瓶颈时才考虑 Tensor Core，只有 SFU 被证明是主瓶颈且通过 accuracy test 时才考虑可选近似 cosine。Pi 可在后续改为 uint16，以进一步降低参数流量。
