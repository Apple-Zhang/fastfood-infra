# fastfood-infra：实现、数值语义与优化档案

## 文档目的与版本锚点

本文记录 `fastfood-infra` 的数学原理、软件架构、CUDA baseline、从 baseline 到当前工作树的优化过程、数值与资源语义、测试和性能证据，以及当前 profiling 所能支持的瓶颈结论。目标读者是需要继续开发、审查或复现该项目的 CUDA/PyTorch 开发者。

版本口径：

- **baseline**：Git 提交 `98b87db`（`chore: establish pre-optimization baseline`）。它不是 PyTorch 朴素实现，而是已经包含 CUDA transform、fused reduce/apply、block/row-major 和 benchmark 的可用版本。
- **后续独立提交**：`4f1d0b6` 增加 PyTorch 包装层及 MNIST/CIFAR-10 demo；它与 CUDA radix-4 优化是两个不同维度的工作。
- **当前 CUDA 版本**：本文撰写时工作树中的实现。主要改动是 N=4096 radix-4/阶段融合、独立 FWHT 快路径和 reduce tile 重构。
- **主要实测环境**：RTX 3090、`sm_86`、CUDA toolkit 12.6、PyTorch 2.5.0+cu124、FP32。`sm_89` 只验证了编译产物，没有 RTX 4090 实测。

文中使用三类证据标签：

- **已验证**：可由当前源码、测试、CUDA-event benchmark、资源审计或 Nsight Systems 报告直接支持。
- **静态推导**：由算法、grid、shared/register 数量或理论字节量计算，不等于硬件计数器实测。
- **待验证**：需要 Nsight Compute、更多硬件或额外 A/B 才能确认，不写成既定事实。

相关专题资料：

- 使用说明与结果摘要：`README.md`。
- HadaCore、Dao-AILab 一手资料与原型记录：`benchmarks/hadamard-transform-research.md`。
- PyTorch 训练示例：`demo/README.md`。
- 完整 benchmark 原始数据：`benchmarks/results/*.json`。
- 当前 Nsight Systems 报告：`benchmarks/results/nsys_fastfood_b256.nsys-rep`。

---

## 1. 数学原理

### 1.1 RBF kernel 与 real-valued RFF

项目逼近的 RBF kernel 为

\[
k(x,z)=\exp(-\gamma\|x-z\|_2^2)
      =\exp\left(-\frac{\|x-z\|_2^2}{2\sigma^2}\right),
\qquad
\sigma=\frac1{\sqrt{2\gamma}}.
\]

若投影向量满足

\[
w\sim\mathcal N(0,\sigma^{-2}I),\qquad b\sim\operatorname{Uniform}[0,2\pi),
\]

定义单个随机特征

\[
\phi(x;w,b)=\sqrt2\cos(w^\top x+b),
\]

则利用 Gaussian 特征函数和随机相位，可得

\[
\mathbb E_{w,b}[\phi(x;w,b)\phi(z;w,b)]
=\mathbb E_w[\cos(w^\top(x-z))]
=k(x,z).
\]

使用 D 个特征并除以 D：

\[
\Phi_{b,j}=\sqrt{\frac2D}\cos(v_j^\top x_b+\beta_j),
\qquad
\Phi(x)\Phi(z)^\top\approx k(x,z).
\]

因此当前实现的两个 scale 都有明确数学含义：

\[
\texttt{projection\_scale}=\frac1{\sigma\sqrt N}
=\sqrt{\frac{2\gamma}{N}},
\qquad
\texttt{output\_scale}=\sqrt{\frac2D}.
\]

这里不是 `sqrt(gamma)`，也不是神经网络初始化中常见的 `1/sqrt(d)`。

Fastfood 用结构化矩阵生成投影 \(v_j\)，避免显式存储 D×d 的 Gaussian 矩阵。它是**结构化 Monte Carlo 近似**，并不产生与独立 Gaussian RFF 完全相同的随机分布或误差；随机近似误差也不能与 CUDA 数值正确性混为一谈。

### 1.2 未归一化 Walsh–Hadamard 算子

令 \(N=2^m\)。当前 FWHT 计算

\[
y=H_Nx,
\]

其中

\[
H_2=
\begin{bmatrix}
1&1\\
1&-1
\end{bmatrix},
\qquad
H_N=H_2^{\otimes m}.
\]

逐元素形式为

\[
y_i=\sum_{j=0}^{N-1}
(-1)^{\operatorname{popcount}(i\mathbin{\&}j)}x_j.
\]

当前 API 不做 `1/N` 或 `1/sqrt(N)` 归一化，因此

\[
H_N^2=NI,\qquad H_N^{-1}=\frac1N H_N.
\]

FWHT 不构造完整矩阵。其 radix-2 butterfly 对下标相差 stride 的元素执行

\[
(a,b)\longmapsto(a+b,a-b),
\qquad
stride=1,2,4,\ldots,N/2.
\]

总工作量为 \(N\log_2N\) 次加法或减法，没有矩阵乘法所需的乘法。`fastfood/reference.py::reference_fwht` 是这一过程的 PyTorch 参考实现；`naive_hadamard` 测试再独立构造 dense Hadamard 矩阵，避免只用同一算法自证。

### 1.3 Fastfood block

结构化构造来自 Le、Sarlós、Smola 的 *Fastfood: Approximating Kernel Expansions in Loglinear Time and Memory*（ICML 2013，PMLR：`https://proceedings.mlr.press/v28/le13.html`）。

这里使用 2 的幂，是因为当前 \(H_N=H_2^{\otimes m}\) 递归构造直接定义在 \(N=2^m\) 上。非 2 次幂 d 通过补零进入该算子；补零只增加计算维度，不改变原输入的非零坐标。

定义

\[
N=\operatorname{next\_power\_of\_2}(d),
\qquad D=KN,\qquad D\bmod N=0.
\]

输入 \(x\in\mathbb R^d\) 逻辑补零为 \(\tilde x\in\mathbb R^N\)，但不实际分配 `[B,N]` 的 padded X。

每个 block 的投影矩阵为

\[
V_k=\frac1{\sigma\sqrt N}S_kH_NG_k\Pi_kH_NB_k,
\]

每个 \(V_k\) 是 N×N；先堆叠为

\[
\widetilde V=\begin{bmatrix}V_1\\\vdots\\V_K\end{bmatrix}
\in\mathbb R^{D\times N}.
\]

因为补零位置不参与投影，也可只保留前 d 列，记为

\[
V=\widetilde V[:,0:d]\in\mathbb R^{D\times d},
\qquad
\Phi=\sqrt{\frac2D}\cos(X_{\rm pad}\widetilde V^\top+\beta)
=\sqrt{\frac2D}\cos(XV^\top+\beta).
\]

`dense_fastfood_matrix` 最后的 `[:, :params.d]` 正是在做这一列截取。

算子严格从右向左作用。对第 k 个 block：

\[
\boxed{z_k=H_NG_k\Pi_kH_NB_k\tilde x}
\]

随后计算

\[
\Phi_{b,kN+i}
=\sqrt{\frac2D}
\cos\left(\frac{S_{k,i}z_{b,k,i}}{\sigma\sqrt N}+\beta_{kN+i}\right).
\]

参数含义和存储约定：

| 参数 | shape / dtype | 数学含义 |
|---|---|---|
| `B_params` | `[K,N]` / uint8 | 0/1 分别表示 -1/+1，构成对角随机符号矩阵 |
| `Pi_params` | `[K,N]` / int32 | zero-based source index，构成随机置换 |
| `G_params` | `[K,N]` / FP32 | 独立标准正态对角缩放 |
| `S_params` | `[K,N]` / FP32 | normalized-chi 对角缩放 |
| `bias` | `[D]` / FP32 | RFF 随机相位 |

置换采用 **gather** 约定：

\[
(\Pi_k u)[i]=u[\texttt{Pi\_params}[k,i]].
\]

`dense_fastfood_matrix` 中相应的 one-hot 赋值是

```python
permutation[indices, Pi_params[k].long()] = 1.0
```

修改置换方向时必须同时修改 CUDA、dense reference、feature reference 和测试，不能只改一处。

随机参数为：

\[
B_{k,i}\in\{-1,+1\},\quad
G_{k,i}\sim\mathcal N(0,1),\quad
S_{k,i}=\sqrt{\chi^2_N/N},\quad
\beta_j\sim U[0,2\pi).
\]

其中 \(\mathbb E[S_{k,i}^2]=1\)。

归一化可以用条件二阶矩检查。令 \(u=H_NB\tilde x\)，由于 B 和置换都是正交变换且 \(H_N^2=NI\)：

\[
\|u\|^2=N\|\tilde x\|^2.
\]

再令 \(v=G\Pi u\)。固定 u、对独立零均值单位方差的 G 取期望：

\[
\mathbb E[vv^\top\mid u]=\|u\|^2I=N\|\tilde x\|^2I.
\]

因此第二次 H 的任一输出 \(z_j=\sum_\ell H_{j\ell}v_\ell\) 满足

\[·
\mathbb E[z_j^2\mid u]
=\|u\|^2=N\|\tilde x\|^2.
\]

最后由 \(\mathbb E[S^2]=1\) 和 projection scale 得到

\[
\mathbb E\left[\left(\frac{Sz_j}{\sigma\sqrt N}\right)^2\right]
=\frac{\|\tilde x\|^2}{\sigma^2}.
\]

这解释了为什么未归一化的两次 H 最后只额外保留一个 \(1/(\sigma\sqrt N)\)。

### 1.4 三个生产算子

令 `X.shape=[B,d]`：

| API | 数学结果 | 输出 shape | 是否物化完整 Phi |
|---|---|---:|---|
| `fastfood_transform(X,p)` | \(\Phi\) | `[B,D]` | 是 |
| `fastfood_reduce(X,r,p)` | \(\Phi^\top r\) | `[D]` | 否 |
| `fastfood_apply(X,g,p)` | \(\Phi g\) | `[B]` | 否 |

`fastfood_rbf_features` 是 `fastfood_transform` 的语义别名。`fastfood_fwht` 则只执行一次独立的未归一化 FWHT，不执行 Fastfood 的符号、置换、第二次 FWHT 或 cosine。

reduce 和 apply 不是简单的“transform 后再做一个免费 dot”：

- reduce 对每个输出维 j 计算 \(y_j=\sum_b r_b\Phi_{b,j}\)，跨 batch 归约；
- apply 对每个输入行 b 计算 \(y_b=\sum_j g_j\Phi_{b,j}\)，跨特征维归约；
- 两者的输出布局、并行方式、归约方向和浮点求和顺序均不同。

### 1.5 复杂度与显存动机

对单个输入行：

| 方法 | 投影计算量 | 投影参数存储 |
|---|---:|---:|
| Dense Gaussian/RFF | \(O(Dd)\) | \(O(Dd)\) |
| Fastfood | \(O(KN\log_2N)=O(D\log_2N)\) | \(O(KN)=O(D)\) |
| Exact RBF，B 个样本 | \(O(B^2d)\)，不经过 D 维投影 | 无需 D×d 投影 |

目标尺寸 `d=N=4096,D=65536,K=16` 下：

- dense 投影矩阵有 268,435,456 个 FP32，约 **1 GiB**；
- Fastfood 五类参数共 1,114,112 bytes，约 **1.0625 MiB**；
- X 在 B=256 时为 **4 MiB**；
- 显式 Phi 在 B=64/128/256 时分别为 **16/32/64 MiB**；
- fused apply 的 `[K,B]` partial 在 B=256 时只有 **16 KiB**。

因此 fused 的首要价值不仅是延迟，还包括避免完整 Phi 的分配、写回和再次读取。

---

## 2. 软件架构与调用边界

术语约定：

- 表格中的 **B** 是 batch size；公式中的 \(B_k\) 和代码中的 `B_params` 是随机符号矩阵，二者无关。
- **Fastfood block** 指第 k 个 N 维投影分块；CUDA thread block 一律称为 **CTA**。
- **stage** 指一个逻辑 Hadamard 基数层；一次循环/“轮”可以融合两个 stage。外部论文中的 pass 是更大的数据交换阶段，不与 stage 混用。
- **阶段融合** 指 sign→H4 或 Pi/G→H4；**fused reduce/apply** 指不物化 Phi 的算子融合。两者是不同层次。
- **register-X** 指 row-major、N=4096/512 threads 时每线程用 8 个寄存器保存输入行的特化。
- **bank conflict** 指同一 warp 的多个 lane 访问同一 shared-memory bank 的不同地址而产生串行化；它是待计数器测量的硬件事件，不因存在随机 Pi 就自动成立。
- **stretch goal** 是项目的挑战目标，不是硬件保证；**尾部波次** 是最后不足填满所有 SM 的一批 CTA。

### 2.1 文件职责

| 文件 | 职责 |
|---|---|
| `fastfood/params.py` | 参数验证、随机生成、设备迁移、序列化 |
| `fastfood/api.py` | 生产 Python API，惰性加载扩展，传递 tuning 参数 |
| `fastfood/reference.py` | PyTorch FWHT/Fastfood/reduce/apply reference 和 exact RBF |
| `fastfood/torch_layer.py` | 固定随机特征的 `nn.Module` 包装及 softmax 分类器 |
| `csrc/binding.cpp` | pybind11 导出 `fwht/transform/reduce/apply` |
| `csrc/common.cuh` | 通用 FWHT、N=4096 radix-4、单 block Fastfood、padding 和 block reduction |
| `csrc/fastfood_fwht.cu` | 独立 FWHT 及 32768 点半区合并 |
| `csrc/fastfood_transform.cu` | 显式 Phi 的 block/row-major kernel |
| `csrc/fastfood_reduce.cu` | 不物化 Phi 的跨 batch 归约 |
| `csrc/fastfood_apply.cu` | 不物化 Phi 的跨特征归约 |
| `setup.py` | C++17/CUDA 构建、双架构 cubin |
| `benchmarks/bench_fastfood.py` | CUDA-event benchmark、autotune 和流量/FLOP 模型 |
| `benchmarks/profile_fastfood.py` | 单算子 Nsight Compute 启动器 |
| `tests/` | 数学、CUDA、边界、显存和近似误差测试 |
| `demo/` | 固定 Fastfood 特征上的 PyTorch softmax 分类示例 |

### 2.2 调用链

```text
Python API
  → fastfood._C（首次使用时 importlib 惰性加载）
  → csrc/binding.cpp
  → *_cuda 参数/shape/device 检查
  → .contiguous()、输出/workspace 分配
  → OptionalCUDAGuard + 当前 PyTorch CUDA stream
  → CUDA kernel launch
  → C10_CUDA_KERNEL_LAUNCH_CHECK
  → 返回 torch.Tensor
```

核心生产 API 不把 CPU/FP64/FP16/BF16 输入静默转换到 CUDA FP32；这些情况明确报错。非连续输入会调用 `.contiguous()`，这可能产生调用方需要计入的额外分配和拷贝。

`FastfoodFeature` 是更高层的 demo/训练包装，行为有意不同：它会把输入 reshape 为 `[B,d]`，自动转为参数所在设备上的 FP32，并保证 contiguous。它使用显式 `fastfood_transform`，当前没有自定义 backward；demo 只训练后接的线性分类器，Fastfood 随机参数固定。

### 2.3 参数对象与序列化

`FastfoodParams` 是 frozen dataclass，保存 `d/N/D/K/gamma/sigma` 和五类 tensor。构造时检查：

- 标量为正、`gamma/sigma` 有限且满足固定关系；
- N 为 2 的幂，并满足 `N=next_power_of_2(d)`；
- `D=K*N`；
- tensor shape、dtype、contiguity 和共同设备。

`.to(device)` 返回新的参数对象并逐 tensor contiguous。`save_params` 使用带 `format_version=1` 的 CPU payload；`load_params` 使用 `weights_only=True`、先加载到 CPU，再迁移到指定设备。参数文件保证随机特征可复用，避免每次训练重新抽样导致模型语义变化。

需要注意两个层次的支持范围：

- `FastfoodParams` 和独立 FWHT 允许 N 最大到 32768；
- transform/reduce/apply 的 CUDA 入口进一步限制 N≤8192；
- 当前性能快路径只覆盖对齐的 N=4096，其他合法输入仍走通用实现。

---

## 3. Baseline：98b87db 已经怎样实现

### 3.1 设计起点

Baseline 已经具备以下能力：

1. shared-memory FWHT，不在每个 stage 访问 global memory；
2. 显式 Fastfood transform 的 block-major 和 row-major 两种循环顺序；
3. N=4096/512-thread row-major 的 register-X 特化；
4. 不物化 Phi 的 fused reduce/apply；
5. reduce 的 1/2/4-row tile 和 apply 的两级归约；
6. 参数序列化、PyTorch reference、exact RBF、测试和 benchmark。

因此本轮优化的正确问题不是“能否把 PyTorch 改成 CUDA”，而是“能否在保持 FP32 数值语义和通用回退的前提下，降低已有 CUDA kernel 的 shared-stage、同步、workspace 和归约成本”。

### 3.2 Baseline 通用 FWHT

`fwht_first_two_stages(float4)` 在一个寄存器四元组内完成两个 radix-2 stage。对输入 `(x0,x1,x2,x3)`，代码先计算

\[
e_+=x_0+x_2,\quad e_-=x_0-x_2,\quad
o_+=x_1+x_3,\quad o_-=x_1-x_3,
\]

再输出

\[
(e_++o_+,\ e_+-o_+,\ e_-+o_-,\ e_--o_-).
\]

数学上等于

\[
H_4x=
\begin{bmatrix}
1&1&1&1\\
1&-1&1&-1\\
1&1&-1&-1\\
1&-1&-1&1
\end{bmatrix}x.
\]

随后 `fwht_shared` 对 `stride=4,8,...,N/2` 逐 stage 执行 radix-2：

- 使用 `float4` 一次承载四个独立 butterfly；
- 每个 stage 读写 shared；
- 每个 stage 后执行一次 `__syncthreads()`；
- stage 间不访问 global memory。

对 N=4096，单个 FWHT 有：

- 2 个寄存器 stage；
- 10 个 shared radix-2 stage；
- FWHT 内部 1 次首阶段同步 + 10 次 stage 同步，即 **11 次 barrier**；
- 独立 FWHT 还需把最初的 global→shared load 与计算同步，因此整个 local kernel 可计为 12 次；计数时必须说明是否包含输入 load。

Baseline 独立 FWHT 的 grid 为 `(rows,chunks)`：

- `local_n=min(N,16384)`；
- N≤16384 时每个 CTA 处理一整行；
- N=32768 时两个 CTA 分别处理 16384 点半区，再由 `fwht_combine_halves_kernel` 计算

\[
H_{2M}\begin{bmatrix}a\\b\end{bmatrix}
=
\begin{bmatrix}H_Ma+H_Mb\\H_Ma-H_Mb\end{bmatrix}.
\]

独立 FWHT 使用 `local_n` 个 shared floats；输出仍为 out-of-place `empty_like`。

### 3.3 Baseline 单 Fastfood block

通用 `fastfood_single_block` 执行：

```text
global X + B sign
  → work shared
  → 第一次 fwht_shared(work)
  → work[Pi[i]] * G[i]
  → permuted shared
  → 第二次 fwht_shared(permuted)
```

每个 Fastfood block 调用两次 FWHT。把 sign/permutation 边界也计入，baseline N=4096 的完整单 block 为：

- 第一次 FWHT 前 1 次 sign 同步；
- 两次 FWHT 各 11 次同步；
- 两次 FWHT 之间 1 次 permutation 同步；
- 合计 **24 次 CTA barrier**。

这里的 24 是静态代码路径计数，不等于实测 24 个固定延迟单元；不同 barrier 的 warp 到达差异和内存完成状态不同。

### 3.4 Baseline transform

**Block-major（默认）**：

- grid `(B,K)`，一个 CTA 处理一个 `(row,block)`；
- 每 CTA 512 threads（N≥4096 的默认目标）；
- shared 为 `work/permuted`，共 `2N` floats；
- 从 global X 直接 sign-load 到 work，不需要 shared X；
- 每个 CTA 读取一行 X，因此同一行逻辑上被 K 个 CTA 重读；
- 最终乘 S、projection scale、加 bias、标准 `cosf`、乘 output scale，写 `[B,D]`。

**Row-major 通用路径**：

- grid `(B,)`，一个 CTA 顺序循环 K 个 block；
- shared 为 `x/work/permuted`，共 `3N` floats；
- X 只从 global 读入 shared 一次；
- 并行 CTA 数减少 K 倍，但避免 block-major 的逻辑 X 重读。

**Row-major register-X 特化**：

- 仅 `N=4096 && threads=512 && block_major=False`；
- 每线程用 `x[8]` 保存一行，下标为 `threadIdx.x+q*512`；
- shared 只需 `work/permuted` 的 `2N` floats；
- baseline 和当前版本的该 kernel 都调用通用 `fwht_shared`，并未接入新 radix-4 快路径；
- 因而 block/row 的最终对比同时包含循环顺序、并行粒度和 FWHT 实现差异，不能把所有差距都归因于 X 重读。

### 3.5 Baseline fused reduce

**R=1**：

- grid `(B,K)`；
- 每个 CTA 计算一行的第 k 个 block；
- 直接执行 `atomicAdd(output[kN+i], contribution)`；
- output 先由 `at::zeros({D})` 清零；
- shared 为 `2N` floats。

**R=2/4 baseline tile**：

- grid `(ceil(B/R),K)`；
- 先把 R 行 X padding 到 shared `x[R,N]`；
- 使用共享的 `work/permuted` 顺序处理每行；
- 在原来的 X buffer 中累加 R 行 contribution；
- 每个 tile、每个特征只做一次 atomic。

其 shared 数组数为 `(R+2)N`：

| R | 数组 | N=4096 shared/CTA |
|---:|---|---:|
| 1 | 2N | 32 KiB |
| 2 | 4N | 64 KiB |
| 4 | 6N | 96 KiB |

该设计减少 atomic 数量，但增加 shared 占用、预加载和同步，并降低 CTA 数。Baseline 对 N≥4096 的 R=1 使用 512 threads，R=2/4 使用 1024 threads。

### 3.6 Baseline fused apply

**Block-major**：

- 主 kernel grid `(B,K)`；
- 每 CTA 计算一个 block 的 feature，并与 `g[kN:(k+1)N]` 做点积；
- CTA 内用 warp shuffle + shared scratch 做 block sum；
- 只写 `partial[K,B]`；
- 第二个 `fastfood_apply_finish_kernel` 以 256 threads/CTA 汇总 K 个 partial，得到 `[B]`。

**Row-major**：

- 一个 CTA 循环 K 个 block，在行内累计 sum；
- 最后直接写 `output[row]`；
- 不需要 `[K,B]` partial 和第二个 kernel。

`block_reduce_sum` 的流程为：

1. 进入时 `__syncthreads()`，保证此前 shared workspace 已不再被读写；
2. 每个 warp 用 `__shfl_down_sync` 归约 32 个值；
3. lane 0 将每 warp 结果写入 scratch；
4. warp 0 再归约所有 warp；
5. 同步后所有线程读取同一个总数。

大 CTA、小 N 时，超出 N 的线程以 0 参与归约，scratch 使用现有 workspace，不额外分配 global memory。

### 3.7 Baseline 性能与未达目标

Baseline benchmark 使用 warmup=20、repeat=100、CUDA events median。主要结果：

| B | FWHT | transform row | transform block | fused reduce | fused apply |
|---:|---:|---:|---:|---:|---:|
| 64 | 8.19 | 228.35 | 90.27 | 94.21 | 98.30 |
| 128 | 9.22 | 208.90 | 151.55 | 169.98 | 188.42 |
| 256 | 21.50 | 449.54 | 320.62 | 347.14 | 353.28 |

单位均为 µs。Baseline 已明显快于 dense-RFF GEMM，但当时：

- Baseline 原报告将 68 MiB 近似按十进制 68 MB 换算，写成约 73 µs 下界和 4.4×；统一为二进制 MiB 后，320.62 µs 相对约 76.3 µs 下界为 **4.20×**，仍高于设定的 3–4× 目标区间；
- fused 相对当时的 baseline 显式路径只有约 1.07–1.30×，没有达到 2×。该区间与当前 fused 相对“当前显式路径”的区间分母不同，不能直接比较；本轮内核收益应由同一算子的 baseline→当前绝对延迟判断；
- N=4096 每个完整 block 有 24 次 barrier 和频繁的 shared-stage 往返；
- reduce tile 的 shared 随 R 线性增长；
- Nsight Compute 已存在计数器环境问题，不能把“可能是 shared/cos/atomic”写成已测比例。

---

## 4. 优化前的外部方案研究

### 4.1 HadaCore

研究使用 arXiv:2412.08832v1 的 TeX 源码和论文对应代码，而不是只看摘要。其 N=4096 关键点为：

- 仅支持 FP16/BF16；
- 以 16×16 Hadamard 为基例，使用 Tensor Core `mma`；
- 两个 pass、2 次 CTA barrier、约 8 KiB shared 缓冲；
- 输出实际上归一化为 \(H_N/\sqrt N\)，与本地未归一化语义不同。

HadaCore 用更多 FLOP 换取 Tensor Core 吞吐和更少交换。RTX 3090/4090 没有可直接保持当前 FP32 语义的 FP32 Tensor Core 路径；TF32 会额外舍入输入。因此不能把它当作本地 FP32 kernel 的即插即用替代。

### 4.2 Dao-AILab fast-hadamard-transform

该仓库没有独立论文或技术报告，一手依据是 pin 到 `d1a56ee` 的源码。N=4096、FP32 时：

- 256 threads/CTA、一个 CTA/行；
- 每线程 4 元素向量、4 chunks，总计 16 floats/thread；
- 线程内 radix-2、warp shuffle、shared exchange 和寄存器转置；
- 16 KiB shared 缓冲、4 次 barrier；
- 输出未归一化，数学语义更接近本地。

可迁移的是“把部分 stage 移入寄存器/warp，并用少量 shared exchange 完成跨 warp 数据重排”，不是直接调用其库。直接调用一次独立 FWHT 会在两次 H 之间插入 global 往返，破坏 Fastfood 的融合边界。

完整来源、代码行号、论文与代码差异见 `benchmarks/hadamard-transform-research.md`。

### 4.3 优化约束

本轮实际采用的约束为：

1. 生产正确性路径保持 CUDA FP32 和标准 `cosf`；
2. 不全局开启 `--use_fast_math`；
3. 不牺牲非对齐、非 4 倍数 d、非 2 次幂 d 和通用 N 回退；
4. 优先减少 shared stage 和 barrier，而不是只优化最终 dot/atomic；
5. 每次优化同时检查正确性、寄存器、STACK/LOCAL、shared、线程配置和多个 batch；
6. 静态流量降低不等于实际加速，最终以 CUDA-event benchmark 为准。

---

## 5. 从 baseline 到当前版本的逐步优化

### 5.1 第一步：把两轮 radix-2 合成一轮 radix-4

当前 N=4096 快路径先对连续四元组执行 \(H_4\)，再以

\[
stride=4,16,64,256,1024
\]

执行五轮 radix-4。每轮从 shared 读取四个相隔 stride 的值 \(a,b,c,d\)，计算

\[
\begin{aligned}
ab_+&=a+b,&ab_-&=a-b,\\
cd_+&=c+d,&cd_-&=c-d,
\end{aligned}
\]

并写回

\[
\boxed{
\begin{aligned}
y_0&=ab_++cd_+=(a+b)+(c+d),\\
y_1&=ab_-+cd_-=(a-b)+(c-d),\\
y_2&=ab_+-cd_+=(a+b)-(c+d),\\
y_3&=ab_--cd_-=(a-b)-(c-d).
\end{aligned}}
\]

这四项仍是 \(H_4[a,b,c,d]^\top\)，相当于连续执行 stride=s 和 stride=2s 两轮 radix-2。实现使用 `float2`，一个线程同时处理两组独立 radix-4。

重要性质：

- 数学结果不变；
- 理论加减法数量不变；
- 10 个 shared radix-2 stage 合为 5 个 radix-4 stage；
- 每个 FWHT 的 shared-stage barrier 从 10 降为 5；
- stage 间仍不访问 global memory；
- `n=4096` 为编译期常量，但 CTA 线程数仍可以是合法覆盖值，循环按 `blockDim.x` 分派工作。

通用 `fwht_shared` 保留，不因目标 GPU 上有快路径就删除其他 N 的支持。

### 5.2 第二步：融合 sign-load 与第一次 H4

Baseline 先执行

```text
global X → 乘 ±1 → work shared → 同步 → 读取 work 四元组 → H4 → 写 work
```

快路径改为：

```text
global X 四元组 + B 四元组
  → 在寄存器内补零、改符号并直接做 H4
  → 写 work shared
  → 同步
```

省掉 sign 后为首阶段单独准备 shared 数据再读回的往返。`d<4096` 时，`index >= d/4` 的四元组直接生成零，因此仍不物化 padded X。对齐的 d=4000 也由 1000 个 `float4` 精确覆盖，剩余 96 维补零。

### 5.3 第三步：融合 Pi/G 与第二次 H4

Baseline：

```text
work[Pi[i]] * G[i] → 写 permuted → 同步 → 读 permuted 四元组 → H4 → 写 permuted
```

快路径：

```text
int4 读取四个 Pi source + float4 读取四个 G
  → 四次 shared gather
  → 四次显式舍入乘法
  → 在寄存器内直接做 H4
  → 写 permuted
```

这把第二次 FWHT 的首两级吸收到 permutation/scale 阶段。`Pi` 的随机 gather 仍然存在，没有被消除；减少的是额外 shared 准备和首轮往返。

快路径要求：

- `n==4096`；
- d 为 4 的倍数且输入指针 16-byte 对齐；
- `B_params` 指针满足 `uchar4` 所需的 4-byte 对齐；
- `Pi_params`、`G_params` 指针 16-byte 对齐；
- 否则进入原有 scalar/通用 FWHT 路径。

### 5.4 用 `__fmul_rn` 保留数值边界

如果写普通的

```cuda
work[source] * scale
```

编译器可能把 G 乘法与后续 H4 加法收缩为 FFMA。FFMA 只舍入一次，而 baseline 是先舍入乘法、再执行加法。两者数学相同，但 FP32 结果可能相差少量 ULP。

当前快路径使用：

```cuda
__fmul_rn(work[source.x], scale.x)
```

明确保留“乘法先舍入”的边界。临时 A/B 已观察到：

- 强制 `__fmul_rn`：与通用当前算法全部输出逐位一致；
- 不强制：目标测试中最大绝对差约 `1.69e-7`，延迟约 255.98 µs，而不是逐位一致。

这里的延迟只是一次原型 A/B 记录，不用来证明 `__fmul_rn` 能加速；FMA 版本在该轮反而较慢，可能涉及代码生成和运行波动，未做进一步因果归因。选择 intrinsic 的依据是舍入语义。

因此这里的 intrinsic 是**数值语义控制**，不是 fast-math 近似。其他位置仍可能由编译器合法使用 FMA；项目没有声称所有算子跨归约顺序、架构或编译器都逐位一致。

### 5.5 临时原型的直接证据

在未改项目源码的临时 CUDA harness 中，`B=256,N=4096,K=16,D=65536`、512 threads、FP32：

| 指标 | baseline 算法 | radix-4 + 阶段融合 |
|---|---:|---:|
| transform | 330.75 µs | 246.78 µs |
| 加速比 | 1.000× | **1.340×** |
| registers/thread | 37 | 40 |
| STACK / LOCAL | 0 / 0 | 0 / 0 |
| 输出比较 | 基准 | 16,777,216 个输出全部逐位一致 |

该原型只验证了对齐的 `d=N=4096`、B=256 和显式 transform，因此 1.340× 不能直接当作所有形状的收益。原型 40 registers 与集成版本 36 registers 已说明二者不是同一最终二进制；后续集成后的延迟以最终库内审计为准，不能把原型与集成版本的差值解释成某一项单独改动。

后文 Dao 对照中的 radix-4=241.66 µs 来自另一轮同条件 A/B，只用于与该轮 Dao 原型比较，不与本节的 246.78 µs 拼接计算加速比。

研究笔记记录的静态模型把完整 block 的 shared 流量估算为约 768→384 KiB、barrier 24→12。该模型用于说明优化方向；它不是 Nsight 实测字节数，不同统计口径是否计入输入/最终输出必须保持一致。

### 5.6 第四步：集成到独立 FWHT

`fastfood_fwht.cu` 对 `local_n==4096` 且输入 16-byte 对齐时：

1. global `float4` load 后直接执行首个 H4；
2. 写 shared；
3. 五轮 radix-4；
4. `float4` 写回 global。

其他尺寸或非对齐输入继续走原通用路径。N=32768 的两个 16384 点局部变换和跨半区合并没有改变。

独立 FWHT 最终相对 baseline 的加速为：

| B | baseline | 当前 | 加速 |
|---:|---:|---:|---:|
| 64 | 8.19 µs | 7.17 µs | 1.143× |
| 128 | 9.22 µs | 8.42 µs | 1.095× |
| 256 | 21.50 µs | 15.36 µs | 1.400× |

小 batch 的加速不等于大 batch：独立 FWHT 一个 CTA/行，B=64 时只有 64 个 CTA，RTX 3090 有 82 个 SM，还存在并行度和 launch/latency 因素。

### 5.7 第五步：集成到 transform/reduce/apply

N=4096 快路径放入公共 `fastfood_single_block`，因此三条默认 block-major 路径共同受益：

- 显式 transform；
- fused reduce 的 R=1 kernel；
- fused apply 的 block-major 主 kernel。

这样避免三个 `.cu` 文件各复制一套 radix-4，保证数值门槛和回退逻辑集中维护。

Row-major register-X transform/apply 仍调用通用 `fwht_shared`，没有自动获得快路径。新增测试选择它作为独立数值对照：N=4096 的 block-major 快路径必须与 register-X 路径逐元素完全一致。

### 5.8 第六步：重构 reduce tile 的 shared-memory 生命周期

Baseline R=2/4 同时保留：

```text
R 行 padded X + work + permuted
```

当前版本改为：

```text
accumulator + work + permuted
```

处理每一行时直接调用 `fastfood_single_block` 从 global X sign-load，不再预存 R 行 X。当前 tile 流程为：s

1. 将 `accumulator[N]` 清零；
2. 对 tile 内每行依次执行单 block transform；
3. 将该行 feature 乘 `r[row]` 并加入 accumulator；
4. 所有行完成后一次同步；
5. 每个特征执行一次 `atomicAdd`。

资源变化：

| R | baseline shared | 当前 shared | N=4096 当前值 |
|---:|---:|---:|---:|
| 1 | 2N | 2N | 32 KiB |
| 2 | 4N | **3N** | **48 KiB** |
| 4 | 6N | **3N** | **48 KiB** |

收益与代价：

- shared 不再随 R 增长；
- R=4 从 96 降为 48 KiB；
- 仍保持每 tile 一次 atomic；
- 但逐行处理减少了 CTA 数和跨行并行度；
- 更多 shared 并不必然更慢，减少 atomic 也不必然补偿并行度损失。

当前 tiled kernel 为 34 registers、STACK/LOCAL=0。N≥4096 时 R=1/2/4 的默认 threads 统一为 512，替代 baseline 的 R>1 使用 1024。

Autotune 在目标 B=64/128/256 上仍全部选择 R=1，因此默认没有改成多行 tile。保留 R=2/4 是可调能力和正确性覆盖，不宣称它是性能最优路径。

### 5.9 Autotune 与默认配置

Benchmark 扫描：

- transform/apply block-major：256、512、1024 threads；
- reduce：R=1/2/4 与 512/1024 threads；
- transform/apply 的 block/row-major 始终分别测量。

最终主要默认配置：

```python
fastfood_transform(X, p, block_major=True, threads=512)
fastfood_apply(X, g, p, block_major=True, threads=512)
fastfood_reduce(X, r, p, rows_per_tile=1, threads=512)
```

目标 N=4096 下，除 B=256 apply 的 256-thread 配置在某轮出现不足 1% 的边缘优势外，最佳均为 512 threads，因此没有为微小、非稳定优势增加复杂默认分支。

### 5.10 已实验但未采用的路线

#### Dao 风格 warp/register 分解

在同一完整 Fastfood block harness 中：

| 实现 | 延迟 |
|---|---:|
| 同轮 radix-4 | 241.66 µs |
| 未优化标量 exchange，512 threads | 586.75 µs |
| 官方 float4 + row/col + XOR swizzle，512 threads | 420.86 µs |
| 官方 256 threads、16 floats/thread、4 chunks | 336.90 µs |

这些 Dao 原型与 radix-4 输出逐位一致；256-thread 版本为 48 registers、无 spill。但 shuffle、交换和寄存器成本超过 shared 节省，因此**未采用**。该结论针对完整 Fastfood block，不否定 Dao 在其独立 FWHT 目标场景的价值。

#### 随机 Pi 的 XOR swizzle

XOR swizzle 对结构化转置可消除特定 bank conflict；随机 Pi 的访问序列由参数决定，单纯 XOR 只会重排 bank 编号，不能普遍降低冲突。因此没有把它当作无条件优化。

#### 近似 cosine

当前标准 `cosf` 的已审计 SASS 主路径不是简单的一条 `MUFU.COS`，而包含范围约化和多项式计算。临时微基准：

- 逐 feature 物化：`cosf=165.74 µs`，`__cosf=165.89 µs`，约 1.0×；
- 只做归约：84.85→79.87 µs，约 1.062×；
- `[-4π,4π]` 上最大绝对差约 `1.25e-6`，不能外推到任意 gamma 的大参数。

所以没有全局启用 fast math，也没有把 `__cosf` 静默换入正确性路径。

#### In-place 独立 FWHT

In-place 可能减少输出分配和 cache 占用，但理论 global 流量仍是“读 N、写 N”，不会减半。当前 fused 内部两次 H 已在 shared 中完成，不能从独立 in-place 推出 fused 的大幅收益。该方向保留为独立 FWHT 的可选 A/B，而非当前主线。

#### 其他暂不采用项

- `cp.async` 只能搬运，不能完成 sign 变换；X 和参数还有跨 block/row 复用，不能照搬 evict-first。
- Pi 改为 uint16 可减少参数存储和读取，但涉及参数格式、序列化版本和 kernel 改动，当前优先级较低。
- Tensor Core/TF32 不满足当前 FP32 数值语义。
- Hopper TMA、cluster、distributed shared memory 不符合 sm_86/sm_89 的可移植目标。

---

## 6. 当前 CUDA 实现详解

### 6.1 线程与 CTA 约定

CTA（Cooperative Thread Array）即 CUDA thread block。一个 CTA 驻留在一个 SM 上，CTA 内线程通过 shared memory 和 `__syncthreads()` 协作。512 threads 等于 16 个 32-thread warps。

通用线程启发式：

```text
N < 64       → 32 threads
64 ≤ N < 4096 → 256 threads
N ≥ 4096      → 512 threads（目标 transform/reduce/apply）
```

`threads=0` 使用启发式；显式覆盖必须是 32–1024 且为 32 的倍数。更大 CTA 不保证更快，因为它会影响每线程工作量、归约成本、occupancy 和小 N 时的空闲线程。

### 6.2 当前公共单 block 路径

`fastfood_single_block` 是 transform/reduce/apply 的公共数学核心：

```text
对齐 N=4096：
  sign + zero-pad + H4
  → 5 轮 radix-4
  → Pi/G + H4（G 用 __fmul_rn）
  → 5 轮 radix-4

其他合法输入：
  对齐或 scalar sign-load
  → 通用 fwht_shared
  → Pi/G
  → 通用 fwht_shared
```

对齐 N=4096 的完整单 block 从 24 次 barrier 降为 **12 次**：

- sign+H4 后 1 次；
- 第一次五轮 radix-4 共 5 次；
- Pi/G+H4 后 1 次；
- 第二次五轮 radix-4 共 5 次。

最后一轮 FWHT 与 cosine/dot **尚未融合**；不能把未来的 11-barrier 方案写成当前实现。

### 6.3 当前 transform

默认 block-major：

- grid `(B,K)`；
- 每 CTA `2N` shared floats；
- N=4096 使用公共 radix-4 快路径；
- 输出 `[B,D]` 按 row-major 连续布局；
- B<192 时使用 float4 读取 S/bias/permuted 并写 output 的代码分支；
- B≥192 时使用标量 feature loop；两者都调用标准 `cosf`。

源码条件具体为 `gridDim.x >= 192`；block-major launch 的 `gridDim.x=B`，所以这里确实按总 batch 选择代码生成路径，与“每 CTA 处理一个 `(row,block)`”并不矛盾。192 是继承自 baseline 的实现阈值，本文不为它附加未经实测的调优解释。当前逐位测试的 B=3 覆盖向量化分支，B=64/128/256 做数值/性能覆盖，但尚未专门增加 B=191/192 的 bitwise 边界测试。

Row-major：

- 通用路径每 CTA 顺序处理 K 个 block，`3N` shared；
- N=4096/512 threads 使用 8 floats/thread 的 register-X 和 `2N` shared；
- register-X 当前仍为通用 radix-2 FWHT；
- X 只读一次的流量优势不等于更低延迟，实测默认仍选择 block-major。

### 6.4 当前 reduce

R=1 时 grid `(B,K)`，每个 CTA 处理一个 `(row,block)`。这里的“一个 row/CTA”是指一个 row 的一个 N 维分块，不是一个 CTA 处理整行 D 维。

每个 CTA：

\[
y[kN+i]\mathrel{+}=r[row]\cdot\Phi_{row,kN+i}.
\]

`output` 由 `at::zeros` 初始化，随后 FP32 `atomicAdd`。R=2/4 时使用前述 3N shared tile，grid 为 `(ceil(B/R),K)`。

原子归约的优点是无 `[K,B]` 或更大 reduce workspace、无需第二个归约 kernel；代价是跨 CTA 原子更新和非固定求和顺序。

### 6.5 当前 apply

Block-major 主 kernel 对每 CTA 的 N 个 feature 计算

\[
sum_{row,k}=\sum_{i=0}^{N-1}
\Phi_{row,kN+i}g[kN+i].
\]

CTA 内部归约后写 `partial[k,row]`，第二个 kernel 计算

\[
output[row]=\sum_{k=0}^{K-1}partial[k,row].
\]

目标 B=256 时 partial 只有 16 KiB。Nsight Systems 中 `fastfood_apply_finish_kernel` 中位约 1.63 µs，因此当前优化重点不在第二个 kernel。

Row-major 将 K 个 block 的 sum 累积在同一 CTA 内，直接输出 `[B]`，不需要 partial 和 finish kernel，但仍受较少 CTA 和通用 FWHT 路径影响。

### 6.6 Exact RBF reference

`exact_rbf_matvec` 不是自定义 CUDA kernel，而是 PyTorch tile 实现：

1. 分别遍历 X/Z 的 `block_size` 行块；
2. `torch.cdist` 计算至多 `[block_size,block_size]` 的距离 tile；
3. 原地平方、乘 `-gamma`、取 exp；
4. 与对应 r 块做 matvec 并累加。

默认 tile 为 128×128。它用于正确性和 dense/exact 对照，不是 Fastfood fused kernel 的一部分。

---

## 7. 数值语义与正确性边界

### 7.1 数学等价不等于 FP32 逐位一致

以下变化只保证数学等价，通常不保证逐位一致：

- 改变加法括号或 FWHT stage 的结合顺序；
- 将乘法和加法收缩为 FFMA；
- 将 cosine 换成 `__cosf`；
- 改变 reduce 的 R、CTA 数或原子完成顺序；
- 使用不同 BLAS、GPU 架构、CUDA 编译器或 libdevice 版本。

当前 radix-4 是上述“改结合顺序”的一般风险中的一个有意例外：它保留了两轮 radix-2 的同一加法树，而不是重新任意结合；再以 `__fmul_rn` 固定 G 乘法边界。因此 N=4096 快路径在目标测试中与 register-X 路径做到逐位一致。这是比“数学上仍是 Hadamard”更强的局部保证，但不应外推到所有输入、所有编译器或所有算子。

### 7.2 FP32 与 cosine

- 生产输入、参数、中间 shared、输出和累加均为 FP32；
- host 侧 `projection_scale/output_scale` 先由 double 计算，再作为 float kernel 参数；
- 正确性路径使用标准 `cosf`；
- `setup.py` 未传 `--use_fast_math`；
- reduce/apply 的 dot 和归约也不使用 Tensor Core 或 TF32。

### 7.3 Reduce 的可重复性

R=1 的跨 CTA `atomicAdd` 顺序不固定，因此多次调用可能存在 FP32 末位差异。R=2/4 改变 tile 内求和分组和 tile 间原子数量，同样不要求与 R=1 逐位一致；目标测试使用 `rtol=atol=1e-5` 对照。

Apply 在固定形状和配置下使用固定的 CTA/warp 树及 finish 顺序，但其结果仍不要求与 cuBLAS matvec 或 dense reference 逐位一致。

若未来要求 bitwise deterministic reduce，可评估 split-reduction/workspace + 固定第二趟归约，但必须同时衡量额外显存、延迟和精度，不能只改原子策略。

### 7.4 当前数值测试层级

1. **独立数学参考**：dense Hadamard 与 reference FWHT；
2. **dense Fastfood 矩阵**：显式构造 S/H/G/Pi/H/B，验证布局和 scale；
3. **CUDA 对 reference**：使用相对误差或 `assert_close`；
4. **快路径对独立 CUDA 路径**：N=4096、d=4000/4096 要求零误差；
5. **fused 对显式 Phi**：reduce/apply 与 transform+matvec 对照；
6. **RBF 统计近似**：误差随 D 增加而下降，不要求 Monte Carlo 误差为零。

### 7.5 RBF 近似误差实例

同一最大参数集的嵌套前缀、固定测试数据：

| D | kernel relative L1 | Gram relative Frobenius | downstream matvec relative L2 |
|---:|---:|---:|---:|
| 512 | 0.042287 | 0.053152 | 0.045449 |
| 2048 | 0.024871 | 0.030898 | 0.024928 |
| 8192 | 0.018275 | 0.021997 | 0.012420 |

该表验证的是固定样例上的统计趋势，不是所有数据分布上的理论误差上界。

---

## 8. 资源分配与显存账本

### 8.1 当前二进制资源审计

对当前 `fastfood/_C.cp312-win_amd64.pyd` 执行 `cuobjdump --dump-resource-usage`，以下结果在 `sm_86` 和 `sm_89` 上一致：

| kernel | registers/thread | STACK | LOCAL |
|---|---:|---:|---:|
| `fwht_local_kernel` | 26 | 0 | 0 |
| `fwht_combine_halves_kernel` | 12 | 0 | 0 |
| `fastfood_transform_single_kernel` | 36 | **32** | 0 |
| `fastfood_transform_register_x_kernel` | 36 | 0 | 0 |
| `fastfood_transform_kernel`（通用 row） | 32 | 0 | 0 |
| `fastfood_reduce_single_kernel` | 26 | 0 | 0 |
| `fastfood_reduce_kernel`（R=2/4） | 34 | 0 | 0 |
| `fastfood_apply_single_kernel` | 28 | 0 | 0 |
| `fastfood_apply_register_x_kernel` | 38 | 0 | 0 |
| `fastfood_apply_kernel`（通用 row） | 35 | 0 | 0 |
| `fastfood_apply_finish_kernel` | 40 | 0 | 0 |

注意资源字段的边界：

- `REG` 是编译器报告的每线程寄存器数；
- `STACK` 和 `LOCAL` 是不同字段，`transform_single` 的 `STACK:32` 不能误写成所有 stack 都为零；
- 当前所有函数均报告 `LOCAL:0`，可作为没有额外静态 local 分配的证据，但 stack frame、实际 local traffic 和 spill 指令仍应结合 SASS/Nsight 检查，不能仅凭一个字段作绝对断言；
- `cuobjdump` 的 `SHARED:0` 是静态 shared 字段；这些 kernel 的 workspace 主要来自 launch 时指定的 `extern __shared__` 动态内存，必须结合 host launch 计算。

`cuobjdump --list-elf` 显示 8 个 cubin：apply、fwht、reduce、transform 各自包含 `sm_86` 和 `sm_89`。这证明双架构代码已生成，不证明 RTX 4090 上运行过。

### 8.2 动态 shared-memory 分配

以 FP32、每 N floats 为 4N bytes 计算：

| 路径 | shared 数组 | N=4096 | N=8192 |
|---|---|---:|---:|
| 独立 FWHT local | N | 16 KiB | 32 KiB |
| block-major transform/apply | 2N | 32 KiB | 64 KiB |
| row register-X transform/apply | 2N | 32 KiB | 不适用 |
| 通用 row transform/apply | 3N | 48 KiB | 96 KiB |
| reduce R=1 | 2N | 32 KiB | 64 KiB |
| reduce R=2/4 | 3N | 48 KiB | 96 KiB |

独立 FWHT 的 N=16384 需要 64 KiB/CTA；N=32768 仍是每个 local CTA 处理 16384 点，因此同样为 64 KiB/CTA，而不是把整行 32768 点放进 128 KiB shared。按 100 KiB shared 约束静态推导，这类 64 KiB local kernel 每 SM 只能驻留 1 个 CTA。

当动态 shared 超过 48 KiB 时，代码调用 `cudaFuncSetAttribute(...MaxDynamicSharedMemorySize...)`。reduce 还显式检查 100 KiB 上限。N>8192 被 transform/reduce/apply 入口拒绝，因此这些大 shared 配置不会无限增长。

### 8.3 N=4096 的静态 occupancy 上限分析

以下采用 CUDA compute capability 8.6 的资源规格：每 SM 64K 32-bit registers、最多 1536 resident threads，以及约 100 KiB 可用 shared 配置量级。它们是架构/规格参数，不是本轮实测计数器。对默认 512-thread、2N=32 KiB 的目标 block kernel：

- 3 个 CTA 需要 1536 threads、96 KiB shared；
- transform 的寄存器需求约为 `36×1536=55,296`；
- reduce/apply 的寄存器需求更低；
- 因而静态上限为 **3 CTA/SM、48 warps/SM**。

这是资源约束推导，不是 Nsight 的 achieved occupancy。实际占用还受调度、尾部波次和其他运行时因素影响。若再按每 warp 256 个寄存器的分配粒度保守估算，36 registers/thread 会落入约 40/thread 的分配档，3 CTA 约为 61,440 registers；仍可容纳，但一旦进入 41–48/thread 档就不再满足 3 CTA。因此后续融合不能把 36→41 当作无关紧要的一点点增长。最终应以 CUDA occupancy API 或 Nsight 为准。

3N=48 KiB 的通用/reduce tile 在 100 KiB shared 约束下通常最多 2 CTA/SM；N=8192 的 2N=64 KiB 路径只能容纳 1 CTA/SM。因此不能把小 N 或目标 N=4096 的 occupancy 结论外推到所有尺寸。

Register-X 每线程 8 个 float 经过编译后 `LOCAL:0`，说明目标构建没有把该数组退化为明显的 local-memory 数组；但 register-X 路径仍因通用 FWHT 和循环顺序而慢于默认 block-major。

### 8.4 Global memory 与临时对象

目标 B=256、D=65536：

| 路径 | 主要输出/workspace | 完整 Phi |
|---|---:|---|
| transform | Phi = 64 MiB | 是 |
| reduce | output = 256 KiB，另需清零 | 否 |
| apply block | partial = 16 KiB，output = 1 KiB | 否 |
| apply row | output = 1 KiB | 否 |

此外：

- 参数约 1.0625 MiB，可在多次调用间复用；
- padded X 不物化；
- `.contiguous()` 对非连续输入可能额外复制；
- PyTorch caching allocator 的 reserved memory 不等于单次算子的 live allocation；
- 测试使用 `memory_allocated/max_memory_allocated` 检查 fused 临时分配，目标是小于 1 MiB，而不是要求 allocator 永不持有缓存。

### 8.5 参数布局对访问的影响

所有参数按 `[K,N]` block 连续：

- 同一 `(row,k)` CTA 使用连续的 B/Pi/G/S 和 bias 区间；
- 不同 row、相同 k 的 CTA 重用相同参数，存在 cache 复用机会；
- block-major 的 X 被相同 row 的 K 个 CTA 逻辑重读，但 X 在 B=256 时只有 4 MiB，可能受到 RTX 3090 6 MiB L2 的影响；
- 因此 benchmark 的 logical bytes 不是实际 DRAM bytes，尤其不能把 `K×X` 全部当作必然 miss 的 HBM 流量。

---

## 9. Infra、构建与 PyTorch 集成

### 9.1 构建

`setup.py` 使用 `torch.utils.cpp_extension.CUDAExtension` 和 Ninja：

- Python ≥3.10；
- C++17；
- CUDA 12.x；
- PyTorch ≥2.0 的 CUDA build；
- Windows 使用 MSVC `/O2`，Linux 使用 GCC `-O3`；
- NVCC 使用 `-O3 -std=c++17 -lineinfo`；
- 显式生成 `sm_86` 和 `sm_89`，没有启用 fast math。

标准命令：

```bash
python -m pip install -e . --no-build-isolation
# 或
python setup.py build_ext --inplace
```

Windows 当前 shell 若没有 MSVC 环境，需要先调用 VS2022 的 `vcvars64.bat`，再设置 `DISTUTILS_USE_SDK=1` 并构建。`-lineinfo` 为 profiler 提供源码关联信息，不等同于已经取得硬件计数器。

### 9.2 错误处理与 stream 语义

- `TORCH_CHECK` 检查 CUDA/FP32/shape/dtype/device 和 tuning 范围；
- `OptionalCUDAGuard` 保证在输入所在 GPU 上运行；
- kernel 使用 `at::cuda::getCurrentCUDAStream()`，不硬编码 default stream；
- launch 后使用 `C10_CUDA_KERNEL_LAUNCH_CHECK`；
- 空 batch 返回合法空输出；reduce 的空 batch 输出仍为零初始化的 `[D]`。

### 9.3 PyTorch demo

`FastfoodSoftmaxClassifier` 由固定 `FastfoodFeature` 和 `nn.Linear(D,num_classes)` 组成。Demo：

- 支持 MNIST/CIFAR-10；
- 训练/验证按 9:1 固定 seed 切分；
- Adam 只优化 `model.classifier.parameters()`；
- 保存验证集最优模型，再评估测试集；
- 当前选择显式 Phi 以直观接入 `nn.Linear`，不是 fused apply 的训练最优实现。

已有结果：MNIST `D=32768,gamma=0.01` 测试准确率 97.45%；CIFAR-10 `D=32768,gamma=0.005` 为 54.39%。这些数字只是“原始像素 + 固定随机特征 + 线性 softmax”的示例，不是 CUDA kernel 正确性的替代品。

当前包装层的 infra 边界：

- `params` 是普通 dataclass 属性，没有注册为 `nn.Module` buffers；
- 因而不会自动进入 `state_dict`，也不能依赖 `model.to()` 自动迁移；
- 构造时应指定正确 device，模型保存/恢复需要同时管理 Fastfood 参数；
- 若对输入梯度或端到端训练有需求，需要另行定义 autograd/backward 语义。

---

## 10. 测试体系

本文定稿时，在当前工作树、RTX 3090 环境重新执行下述 pytest 命令，实测 **64 passed in 2.53s**。测试并非只检查一个目标尺寸，而是分层覆盖：

| 类别 | 覆盖内容 |
|---|---|
| FWHT 数学 | 独立 dense Hadamard、reference、CUDA、`H(Hx)/N=x` |
| FWHT 尺寸 | N=32/256/1024/4096/32768 |
| Dense Fastfood | 显式 S/H/G/Pi/H/B 矩阵与 feature reference |
| transform | 多组 d/D，block/row-major，目标快路径 |
| reduce/apply | B=1/7/64/256，小尺寸 dense 对照和目标尺寸 |
| reduce tile | R=1/2/4，目标 N=4096 的数值对照 |
| 非规则输入 | 非 2 次幂 d、非 4 倍数 d、非连续、非 16-byte 对齐 |
| CTA 边界 | 小 N 配 1024-thread apply |
| 参数 | seed 复现、置换合法性、序列化 round-trip、目标占用 |
| 错误行为 | CPU、非 FP32、非法 D 等明确报错 |
| 显存 | fused 不分配完整 Phi、重复 50 次无 live allocation 增长 |
| RBF 近似 | nested D 下 kernel/Gram/matvec 误差下降 |

关键目标测试：

- `d=4000/4096,D=65536`：block-major radix-4 与 register-X **rtol=atol=0**；
- `d=4000,B=7`：reduce R=2/4 与 R=1 使用 `rtol=atol=1e-5`；
- B=64/128/256 的目标 fused matvec 与显式 Phi 对照；
- D=16384/32768/65536 的扩展性本轮做过 smoke 和 benchmark，但尚未全部固化为永久 pytest 用例。

常用命令：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests/test_rbf.py -q -s -p no:cacheprovider
```

---

## 11. Benchmark 方法与结果

### 11.1 计时口径

`benchmarks/bench_fastfood.py`：

- warmup≥20、repeat≥100；
- 每次调用前后记录 CUDA event，最后统一 host synchronize；
- 参数和 dense projection 初始化在计时外；
- 禁用 TF32；
- 报告 median/mean/min、逻辑 GB/s、effective GFLOP/s、是否物化 Phi 和 speedup；
- fused speedup 的分母/分子为同一优化后代码中的显式 `fastfood_transform + matvec` 与 fused 调用，不是与 baseline transform 混合比较。

主 benchmark 的参数 seed 为 7，数据 generator seed 为 8；X/r/g 使用标准正态分布，独立 FWHT 输入是 X 的零填充版本。脚本不锁 GPU clock，也不做每轮 L2 flush。Cosine 的输入范围受这些固定随机参数、gamma 和数据分布影响，近似 cosine 的微基准不能外推到任意输入。

注意事项：

- CUDA-event 延迟不是完整 Python wall-clock；
- 没有每轮 L2 flush，cache 重用是实际运行条件的一部分；
- GPU clock、其他进程和异常长尾可影响 mean，因此主要报告中位数；
- 不同日期/批次的结果可有数个百分点波动，不应把跨文件微小差异写成代码收益。

一个现成的噪声对照是未接入新快路径的 row-major transform：相同代码在 baseline/current 两个 JSON 中仍漂移约 0.2%–6.4%，且 B=64→128 的个别批次出现工作量翻倍而延迟下降。因此，小个位数百分比差异不视为统计显著的优化收益；表中小数只用于复算当次记录，若需严格结论应增加重复批次、误差区间和锁频条件。

直接以脚本路径运行时可能遇到项目包导入路径问题；当前 Nsight/模块复现推荐使用。下面命令用于快速复现核心 Fastfood kernel，复现包含 dense/exact 的完整表格时应去掉两个 `--skip-*`：

```bash
python -m benchmarks.bench_fastfood \
  --d 4096 --D 65536 --batch-sizes 64 128 256 \
  --skip-dense --skip-exact
```

### 11.2 Logical bytes 与 effective FLOP 模型

独立 FWHT：

\[
bytes=4(2BN),\qquad FLOPs=BN\log_2N.
\]

Block-major transform：

\[
bytes=4(KBd+BD),
\qquad
FLOPs=2BD\log_2N+6BD.
\]

Row-major transform 将第一项 `K×B×d` 改为 `B×d`。Reduce/apply 再计入各自输出、partial 和 `2BD` dot FLOPs。参数读取、cache 命中和实际原子流量不计入该简化模型。

Cosine 被计为一个 effective FLOP，只用于跨实现的统一报表，**不代表其真实硬件指令成本**。

### 11.3 Baseline 与当前主要 kernel 对照

| operation | B=64 baseline→当前 | B=128 baseline→当前 | B=256 baseline→当前 |
|---|---:|---:|---:|
| FWHT | 8.19→7.17，1.143× | 9.22→8.42，1.095× | 21.50→15.36，1.400× |
| transform block | 90.27→65.54，1.377× | 151.55→110.59，1.370× | 320.62→245.76，1.305× |
| fused reduce | 94.21→71.68，1.314× | 169.98→121.82，1.395× | 347.14→244.74，1.418× |
| fused apply | 98.30→70.66，1.391× | 188.42→130.27，1.446× | 353.28→263.17，1.342× |

单位为 µs。Row-major transform 没有接入新快路径，当前数字约 228.91/222.21/453.63 µs，不能期待它获得 block-major 的同等收益。

### 11.4 当前完整对照

| B | transform block | fused reduce | fused apply | dense-RFF GEMM | exact RBF |
|---:|---:|---:|---:|---:|---:|
| 64 | 65.54 | 71.68（1.13×） | 70.66（1.16×） | 1849.34 | 170.50 |
| 128 | 110.59 | 121.82（1.31×） | 130.27（1.20×） | 3915.78 | 162.32 |
| 256 | 245.76 | 244.74（1.33×） | 263.17（1.23×） | 7460.42 | 531.97 |

单位为 µs；fused 括号是相对同一优化后显式 transform+matvec 的加速。目标 transform 相对 dense-RFF GEMM 为 28.22×/35.41×/30.36×。Dense 和 exact 数字受 BLAS、shape 和运行批次影响，不应作为 CUDA 优化本身的加速证据。

原始数据：

- baseline：`benchmarks/results/rtx3090_b64_b128_b256.json`；
- 当前完整批次：`benchmarks/results/rtx3090_optimized_b64_b128_b256.json`。

### 11.5 D=16384/32768/65536 专项扩展性

固定 `d=N=4096`，分别取 K=4/8/16。下表来自三个独立 D 批次，单位 µs：

| B | D（K） | transform block | transform row | fused reduce（speedup） | fused apply（speedup） |
|---:|---:|---:|---:|---:|---:|
| 64 | 16384（4） | 24.58 | 46.08 | 28.67（1.04×） | 29.94（1.09×） |
| 64 | 32768（8） | 38.91 | 117.76 | 43.01（1.05×） | 45.06（1.02×） |
| 64 | 65536（16） | 60.05 | 212.99 | 63.49（1.29×） | 67.58（1.23×） |
| 128 | 16384（4） | 34.82 | 60.42 | 37.89（1.24×） | 39.94（1.26×） |
| 128 | 32768（8） | 60.42 | 112.64 | 63.49（1.32×） | 68.10（1.20×） |
| 128 | 65536（16） | 111.62 | 221.18 | 116.94（1.40×） | 129.02（1.25×） |
| 256 | 16384（4） | 65.54 | 112.64 | 63.49（1.35×） | 68.61（1.31×） |
| 256 | 32768（8） | 122.88 | 223.23 | 126.98（1.31×） | 137.22（1.25×） |
| 256 | 65536（16） | 239.10 | 457.73 | 252.93（1.30×） | 265.22（1.24×） |

对账说明：D=65536 在完整批次与专项批次中确实得到不同中位数，例如 B=64 transform 为 65.54 vs 60.05 µs，B=256 为 245.76 vs 239.10 µs。它们属于同一代码在不同运行批次的测量结果，差异不能归因于代码改动；表中三位小数用于忠实复算当次记录，不表示达到千分位统计置信度。Baseline→当前加速只使用同一基准口径的对应 JSON，D 扩展趋势只在专项批次内部讨论。

读法：

- block-major 在这些批次始终优于 row-major；
- fused 延迟可以大于单独 transform，因为它还包含 dot/归约；应比较括号中的完整显式路径加速比；
- 小 D、小 batch 的 fused 当次加速比只有 1.02–1.09×；尤其 1.02× 可能无法与上述跨批次波动区分，但不物化 Phi 的显存收益仍成立；
- D 从 16384 扩到 65536（4×）时，B=256 的 transform/reduce/apply 延迟约增长 3.65×/3.98×/3.87×；B=64 呈更强次线性，反映小工作量的 launch/并行度因素；
- 三轮 smoke 中 block/row 输出 `max_abs=0`；reduce/apply 相对显式路径误差仍在约 `1e-7` 量级。这些 D 用例尚未全部加入永久测试。

### 11.6 Roofline 目标的正确解释

B=256 的 X+Phi 最小流量约 68 MiB。以 935 GB/s 估算：

\[
T_{\rm min}\approx
\frac{68\times2^{20}\ \text{bytes}}{935\times10^9\ \text{bytes/s}}
\approx76.3\ \mu s.
\]

当前 245.76 µs 约为该理想下界的 **3.22×**；在同一模型口径下处于项目设定的 3–4× 区间，绝对延迟也处于 200–250 µs 挑战区间。3–4× 和 200–250 µs 都是项目预设工程目标，不是论文定律或硬件保证。

但这不表示“已经达到 HBM 峰值”：

- 该下界忽略参数、partial、cache、同步和 cosine；
- block-major 逻辑重读 X，实际 DRAM 又可能受 L2 复用；
- 它是统一工程目标模型，不是对完整 kernel 的严格可达到性证明。

Fused 2× 目标仍未达到；当前完整批次为 1.13–1.33×。

---

## 12. Profiling 与当前瓶颈归因

### 12.1 Nsight Systems 全时间线

已成功采集 `B=256,d=N=4096,D=65536` 的完整 benchmark CUDA trace，共 1324 个 kernel 记录。报告：

```text
benchmarks/results/nsys_fastfood_b256.nsys-rep
benchmarks/results/nsys_fastfood_b256.sqlite
```

复现命令：

```bash
"/c/Program Files/NVIDIA Corporation/Nsight Systems 2024.5.1/target-windows-x64/nsys.exe" \
  profile --trace=cuda,nvtx --sample=none --stats=true \
  --force-overwrite=true \
  --output=benchmarks/results/nsys_fastfood_b256 \
  python -m benchmarks.bench_fastfood \
  --batch-sizes 256 --skip-dense --skip-exact
```

当前未加入 NVTX ranges，因此 Python 语义主要靠 kernel 名和调用顺序识别。CPU context-switch trace 需要管理员权限，本次未采集。

Nsight kernel 中位数与普通 CUDA-event 复测相互印证：

| kernel/路径 | Nsight median | 普通 event 复测 |
|---|---:|---:|
| transform block | 242.78 µs | 245.26 µs |
| transform row | 481.36 µs | — |
| fused reduce 主 kernel | 244.18 µs | 245.76 µs |
| fused apply 主 kernel | 255.35 µs | 249.86 µs |
| apply finish | **1.63 µs** | 包含在 apply 总调用中 |
| 显式 Phi matvec | 80.61–82.11 µs | 80.90 µs |
| B=256 独立 FWHT | 13.44 µs | 15.36 µs（完整基准批次） |

Profiler 下部分 Fastfood kernel 有明显长尾，因此使用中位数并用普通 event 复测，不使用 profiler 总时间直接计算端到端吞吐。

### 12.2 时间线能确认的结论

**第一，显式路径主要是 transform，而不是 matvec。**

\[
245.3+80.9=326.2\ \mu s,
\]

其中 transform 约占 75.2%，matvec 约占 24.8%。Fused 后剩余时间仍主要在两次 FWHT、Pi/G 和 feature 计算主体。

**第二，apply 第二归约不是瓶颈。** 约 1.63 µs 的 finish 相对约 250 µs 主 kernel 可忽略。

**第三，显式 matvec 接近 HBM bound。** B=256 的 Phi 为 64 MiB：

\[
64\ \text{MiB}/80.9\ \mu s\approx830\ \text{GB/s}.
\]

继续优化 cuBLAS matvec 的空间有限，融合消除其 Phi 读取更有意义。

**第四，在本次** `[4096,4096]` **大输入形状上，独立 FWHT 接近 HBM bound。** 该结论只针对这个额外 A/B 形状。其测得 166.91 µs，读写合计 128 MiB：

\[
128\ \text{MiB}/166.91\ \mu s\approx803\ \text{GB/s}.
\]

但 B=256、N=4096 的独立 FWHT 只有 8 MiB 逻辑流量、约 15.36 µs，即约 546 GB/s，说明较小 batch 仍有并行度/延迟影响。

**第五，现有证据不支持把完整 Fastfood 主 kernel 称为简单 FP32 throughput bound 或纯 HBM bound。** 按报表的简化 FLOP 模型除以时间，transform 的 effective 数值约 2 TFLOP/s；这不是硬件指令吞吐实测，尤其 cosine 只被记为一个 effective FLOP。更直接的对照是：apply 避免写完整 64 MiB Phi，却没有同比例变快。主要成本更可能位于片上 shared FWHT、barrier、随机 gather 和相关执行延迟，但最终比例仍待计数器。

### 12.3 尚不能由当前 profiling 确认的内容

Nsight Compute 2024.3.2 当前仍有异常：通过已定位的完整可执行路径运行时，`--version` 正常，而 `ncu --query-metrics` 的进程退出码为 127，实际采集曾返回 `0xC0000409`。这里的 127 不是 shell 的“找不到 ncu 命令”。Nsight Systems 的 GPU metrics 又明确报告 `ERR_NVGPUCTRPERM`，表明采集时显卡性能计数器权限尚未开放。

所以下列指标当前**没有可信数值**：

- 实际 DRAM/L2 throughput；
- shared-memory bank conflict 和 wavefront replay；
- warp stall 中 barrier、shared、long scoreboard 等占比；
- achieved occupancy；
- cosine/FFMA/SFU 的真实指令占比；
- atomic 的精确额外成本。

需要管理员在 NVIDIA 控制面板的开发者设置中允许 GPU Performance Counters，再重新验证 Nsight Compute。工具已经安装，不需要为 timeline 额外 pip 安装包；若权限修复后旧版 Nsight Compute 仍崩溃，再考虑升级独立 profiler，不能预先断定是版本不兼容。

现有单 kernel 入口：

```bash
python benchmarks/profile_fastfood.py \
  --op transform --batch 256 \
  --output benchmarks/results/ncu_transform_b256
# --op fwht / transform_row / reduce / apply
```

### 12.4 当前瓶颈排序

| 优先级 | 部分 | 当前判断 |
|---:|---|---|
| 1 | 两次 FWHT 的 shared butterfly 与 barrier | 最大优化主体；radix-4 的既有收益也支持该方向 |
| 2 | 随机 Pi shared gather、末级 FWHT→cos/dot 衔接 | 有明确静态成本，但硬件占比待测 |
| 3 | 显式路径的 Phi 物化和 matvec | matvec 接近 HBM 带宽；fused 已消除其主要冗余 |
| 4 | cosine | 既有近似 cosine A/B 只有约 0–6% 收益，不是当前第一嫌疑 |
| 5 | reduce atomic、apply finish | 没有看到其主导总延迟的证据；精确成本待计数器，finish 已基本排除 |

---

## 13. 后续优化路线与评价门槛

### 13.1 先补齐硬件归因

权限恢复后，分别采集 FWHT、transform、reduce、apply，重点检查：

1. DRAM/L2 是否接近硬件上限；
2. shared bank conflict 是否集中在 radix-4 或随机 Pi；
3. barrier/short-scoreboard/long-scoreboard stall；
4. achieved occupancy 是否达到静态 3 CTA/SM 推导；
5. cosine 相关指令和 FFMA 管线；
6. reduce atomic 与 apply block reduction 的差异。

只有这些数据才能把“片上主体”进一步拆成可操作的优化点。

### 13.2 末级 FWHT 与 cosine/dot 融合

候选方向是减少第二次 FWHT 结束后的 shared 读取/同步，直接进入 feature 或 dot。研究笔记中的静态估计约为完整 block 352 KiB、11 barrier，但它尚未实现，不能记为当前收益。

实施门槛：

- 与当前目标路径数值对照；
- 检查寄存器增长、STACK/LOCAL 和 shared；
- 确认 occupancy 没有从 3 CTA/SM 的非预期下降；
- B=64/128/256 和至少三个代表 D 都要测；
- transform、reduce、apply 分别评价，不以单一 kernel 推断全部收益。

### 13.3 Reduce deterministic split-reduction

如果业务需要可重复结果，可使用固定 workspace 和第二趟归约替代跨 CTA 原子。但它是数值/可重复性特性，不假定会加速。需要同时报告：

- 输出误差和逐位可重复性；
- workspace 大小；
- 第二 kernel 延迟；
- 与 R=1 atomic 的端到端对比。

### 13.4 不再重复投入的路线

除非目标或硬件约束改变，不应无新证据地重复：

- 完整 Fastfood block 的 Dao exchange 原型；
- 随机 Pi 上无条件 XOR swizzle；
- 全局 fast math 或静默 `__cosf`；
- 把 in-place 描述为理论 HBM 流量减半；
- 只优化 apply finish 来追求整体大幅提升。

---

## 14. 维护与变更检查清单

### 数学或参数变更

- 保持 `Pi` gather 方向、dense one-hot 和 reference 一致；
- 检查 `sigma=1/sqrt(2 gamma)`、两个 scale 和 bias 区间；
- 参数布局或 dtype 改变时升级序列化格式并更新 round-trip；
- 区分结构化 Monte Carlo 误差与 kernel 数值误差。

### CUDA 快路径变更

- 保留通用 N、非对齐和非 4 倍数 d 回退；
- 检查 zero-padding 不越界读取；
- 明确是否允许 FMA，必要时用逐位测试而非只放宽容差；
- 同时跑 transform/reduce/apply，因为它们共享 `fastfood_single_block`；
- 独立 FWHT 还要测 N=32768 的两半区合并。

### 资源与性能变更

- 重建后重新运行 `cuobjdump --list-elf` 和资源审计；
- 记录动态 shared，而不是只看 `SHARED:0`；
- 同时看 registers、STACK、LOCAL、grid、threads 和 CTA/SM；
- benchmark 至少 warmup=20、repeat=100，以 median 为主；
- 不把 logical GB/s 当作 ncu 实测带宽；
- 不把单个 B/D 的原型收益写成全场景收益；
- RTX 4090 未实测前，只报告 `sm_89` 编译事实。

### 推荐最终验证

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider

python -m benchmarks.bench_fastfood \
  --d 4096 --D 65536 --batch-sizes 64 128 256 \
  --output benchmarks/results/<new-result>.json

cuobjdump --list-elf fastfood/_C*.pyd
cuobjdump --dump-resource-usage fastfood/_C*.pyd
```

---

## 15. 总结

当前版本的核心价值不是单点 FWHT 指令优化，而是以下工程组合：

1. 用 \(H G\Pi H B\) 将 D×d dense 投影降为 D·log(N) 级结构化计算；
2. 用 CPU seeded 参数、统一 gather 约定和多层 reference 固定数学语义；
3. 用 block-major `(B,K)` grid 提高目标 batch 的并行度；
4. 用 N=4096 radix-4、sign→H4 和 Pi/G→H4 融合，将完整单 block 从 24 次 barrier 降为 12 次，同时通过 `__fmul_rn` 在目标测试中保持与 register-X 路径逐位一致；
5. 用 fused reduce/apply 避免完整 Phi，并将 reduce tile shared 固定为 3N；
6. 用通用回退、资源审计、64 项测试和多 D/B benchmark 守住非目标形状与数值边界；
7. 用 Nsight Systems 确认主要剩余成本仍在 Fastfood 主 kernel，而不是 matvec 或 apply finish。

当前最准确的性能结论是：**大规模独立 FWHT 和显式 matvec 已接近 HBM 带宽受限；完整 Fastfood 主 kernel 主要仍是片上 FWHT/shared/同步与相关延迟问题，但精确硬件比例必须等性能计数器恢复后再确认。**
