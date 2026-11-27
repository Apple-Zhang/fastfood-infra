# HadaCore 与 Dao-AILab fast-hadamard-transform：一手资料研究

研究日期：2026-11-24。对象：`F:/code/Fastfood/fastfood-infra`（FP32 Fastfood，`N=4096, K=16, D=65536`，`sm_86/sm_89`，两次未归一化 FWHT/block）。

标注约定：**[P]** = 论文/TeX 源码事实；**[C]** = 官方代码事实（已下载到本地逐行核对）；**[I]** = 本文推断。所有峰值/加速比均为原论文在其测试机上的声明，**不是**本仓库的复现结果。

---

## 0. 速览

| 维度 | HadaCore | Dao-AILab `fast-hadamard-transform` |
|---|---|---|
| 一手论文 | arXiv:2412.08832**v1**（2024-12-12，仅此一版，cs.DC） | **无**独立论文/技术报告；唯一一手材料是仓库代码（§3.1 给出查证） |
| 代码位置 | `meta-pytorch/applied-ai` @ `2391954`，`kernels/cuda/inference/hadamard_transform/`（论文写作时仓库名为 `pytorch-labs/applied-ai`，已重定向） | `Dao-AILab/fast-hadamard-transform` @ `d1a56ee`（2024-04-23，论文 bib 中 pin 的版本） |
| dtype | **仅** fp16 / bf16（`static_assert`） | fp32 / fp16 / bf16，内部统一 `float` 累加 |
| base case | 16×16 Hadamard，用 2 条 `mma.m16n8k16` 实现 | radix-2；16 B 向量为 4（fp32）或 8（16-bit）元素，warp shuffle + shared 转置；N=4096 时两种 dtype 均为 16 元素/线程 |
| 归一化 | **归一化**（常量中折入 1/4 等因子，输出 = `x @ H_N/√N`） | **未归一化**，`scale` 在 store 时乘 |
| 尺寸约束 | 2 的幂，`had_size ≤ 2^15`，`numel % 256 == 0`（否则按行 pad） | `dim ≤ 32768`，`dim % 8 == 0`，非 2 的幂零填充到下一个 2 的幂 |
| 并行粒度 | 1 CTA / 4096 元素（N=4096：8 warp × 2 chunk × 256） | 1 CTA / 1 行（N=4096：256 线程，4 chunk/线程） |
| N=4096 的同步 | 2 次 `__syncthreads` | 4 次 `__syncthreads`（两次 exchange 调用各 2 次） |
| N=4096 的 shared 缓冲（非总流量） | 8 KB | 16 KB（上限 32 KB） |
| 论文性能声明 | A100-PCIe 1.1–1.4×、峰值 3.5×；H100-PCIe 1.0–1.3×、峰值 3.6×（相对 Dao，fp16） | 无声明；README 只给"相对 memcpy 的倍数" |

**本地实测结论**：优化空间不仅存在，而且已被临时原型验证。保持 FP32 且输出逐位一致的 radix-4 + 阶段融合版本，在 RTX 3090、`B=256,N=4096,K=16` 上从 **330.75 µs 降至 246.78 µs（1.340×）**，40 registers、无 spill；详见 §5.2。该算法随后已合入对齐的 N=4096 block-major 与独立 FWHT 路径，64 项测试通过；最终库内 transform 相对基线在 B=64/128/256 分别加速 **1.377×/1.370×/1.305×**。Dao 原型未采用，最终数据和边界见 `README.md`。

---

## 1. 取证方法与下载物

### 1.1 实际下载 URL

| 对象 | URL | 结果 |
|---|---|---|
| HadaCore 论文页 | `https://arxiv.org/abs/2412.08832` | HTTP 200，40,754 B；v1 提交时间 `Thu, 12 Dec 2024 00:12:43 UTC` |
| **HadaCore TeX 源码包** | `https://arxiv.org/e-print/2412.08832` | HTTP 200，2,019,215 B，gzip tar；sha256 `6cbb26c5e2d4a319b4e8d1f56a3c160cdcc7000b874b91e60f62c4b6ff6fd1af` |
| HadaCore 代码（论文引用路径） | `https://github.com/pytorch-labs/applied-ai/tree/main/kernels/cuda/inference/hadamard_transform` | 重定向到 `meta-pytorch/applied-ai`；按 commit `2391954b19988bd76cf3c2ea84c1ce74b68d568b` 取文件 |
| Dao 代码（论文 bib pin） | `https://github.com/Dao-AILab/fast-hadamard-transform` @ `d1a56eee9d502e67faacf61b7b947180d66b32a0` | raw 下载成功 |

下载细节：本机 `curl` 走 schannel 时对 arXiv 报 `CRYPT_E_REVOCATION_OFFLINE (0x80092013)`（证书吊销列表离线），加 `--ssl-no-revoke` 后正常。这是**本地 TLS 吊销检查问题，不是 arXiv 侧封锁**；未使用任何镜像或代理。

### 1.2 TeX 源码包内容（已解压核对）

```
main.tex                 367 行   ← 正文全部可读
code/fwht.tex             20 行   ← 论文 §2.2 的 FWHT 伪代码（framed listing）
references.bib            93 行
main.bbl                 472 行
PRIMEarxiv.sty                    ← 单栏 preprint 模板
figures/{HadamardKernel,QuaRot}.pdf
result_imgs/*_runtime*.pdf, *_speedup*.pdf, BF16_*.pdf
```

`main.tex` 的 SHA-256：`b96c40d1c84786d52a902c766f4fe3b7a49f5e375f7b0b8686f15af39aa09603`。

**一个取证限制**：论文的性能数字全部以 `\includegraphics{result_imgs/*_table.pdf}` 形式嵌入（`main.tex:293-317`），这些 PDF **没有文本层**（`pdftotext` 输出 1 字节），所以 §2.5 的表格数字是把这些 PDF 用 `pdftoppm -r 150` 渲染成图后读出的，末位可能有 ±1 的读取误差；定性结论（量级、趋势）不受影响。

---

## 2. HadaCore

### 2.1 版本与来源

- **[P]** 标题、作者（Krish Agarwal、Rishi Astra @ UT Austin；Adnan Hoque、Mudhakar Srivatsa、Raghu Ganti @ IBM；Less Wright、Sijia Chen @ Meta）见 `main.tex:31-65`。
- **[P]** arXiv 记录无 journal reference、无 comments 字段，只有 DataCite DOI `10.48550/arXiv.2412.08832`；即这是一份**技术报告/preprint**，未见同行评审版本。
- **[P]** 论文自述代码在 `https://github.com/pytorch-labs/applied-ai/tree/main/kernels/cuda/inference/hadamard_transform`（`main.tex:83`、`:87`、`:89` 的脚注；其中 `:89` 是生效的摘要版本）。
- **[C]** 该目录最后一次内容变更是 `c833061`（2024-12-03，"bf16 support, with typecast accum fp32 to bf16 in kernel"），即投稿前 9 天；HEAD `2391954`（2025-08-22）只是仓库改名合并。所以按 `2391954` 取文件等价于论文时的代码。

### 2.2 算法（论文事实）

**[P]** 把 radix-2 的 FWHT 改成 **radix-16**，基例是 16×16 Hadamard：

- 一条 `mma` 是 16×16×8，两条拼成 16×16×16，因此一个 16×16 数据块用 **2 条 mma** 完成 4 个 stage（`main.tex:158`）。
- 一个 256 元素 chunk 视为 16×16：先按行做 16 点，**转置**，再做 16 点，再转置回来 → 得到 256 点 Hadamard（`main.tex:166`）。
- 超过 256：把 `1×n` 看成 `(n/256)×256`，每个 warp 处理若干 256-chunk；store 回 shared、`__syncthreads`、按转置读回，让每个 warp 拿到 `n/256` 那一维的列，再做 256 点（`main.tex:177-186`）。支持到 `2^15 = 256×128`（`main.tex:185`）。
- 非 16 的幂：`d = 2^m · 16^n (0<m<4)`，最后一次迭代用一个"对角拼接 `2^m` Hadamard"的 16×16 矩阵（`main.tex:203`）。
- FLOP 账：`16mn⌈log16 n⌉ ≥ 4mn log2 n`，是 radix-2 `2mn log2 n` 的 **≥2 倍**；作者的理由是 Tensor Core 约 8× FLOPS、shuffle 更少、索引算术更简单、block 尺寸更灵活（`main.tex:209-216`）。

### 2.3 代码事实：数据路径、布局、stage/pass

文件：`kernels/cuda/inference/hadamard_transform/hadamard_transform_cuda.cu`（749 行，sha256 `6eaaedda3f1207112a9c6225f33bc31784eab2271cdd4fdf47f1e384df0a4baa`）。

| 环节 | 实现 | 行号 |
|---|---|---|
| dtype 闸门 | `static_assert(dtype == Half \|\| BFloat16, "Only fp16 and bf16 supported currently")` | `:94` |
| mma | `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`（fp16 累加回 fp16）；bf16 用 `.f32.bf16.bf16.f32` + `cvt.rn.bf16x2.f32` 立刻降回 bf16 | `:47-68` |
| 16×16 | `mma_m16_n16_k16` = 两条 m16n8k16 | `:71-75` |
| 寄存器内转置 | `movmatrix.sync.aligned.m8n8.trans.b16` | `:77-83`, `:502-505` |
| Hadamard 矩阵来源 | **不占 shared、不占 global**：按 `threadid` 位掩码在寄存器里"生成" A-fragment；`log_had_size<4` 时用 `had_16_mask` 做对角拼接 | `:138-244` |
| 全局→shared | `cp.async.cg.shared.global`，sm_89 及以下带 `L2::cache_hint.L2::256B` + `createpolicy.fractional.L2::evict_first` | `:109-136` |
| pass 0 | 每个 warp 处理自己的 256-chunk：从 shared 按 Tensor Core fragment 布局读入（合并访存 + 少量 `__shfl_xor_sync(...,16)`）→ mma → `movmatrix`/寄存器换位 → mma | `:405-437`, `:494-512` |
| pass 边界 | `__syncthreads()`（仅 `log_had_size>8`） | `:262` |
| pass 1 读 | ≥4096：从 shared 按 `rowidx*128+colidx` 交错取数，再用 `__shfl_sync` 换到目标线程，保证合并 | `:264-318` |
| pass 1 写回 | ≥4096：先写 shared，再整体线性 `int4` 刷回 global（合并） | `:601-658` |
| 第二个 barrier | `__syncthreads()` 在 flush 前 | `:647` |
| 启动配置 | `launch_configs_big[3] = {2, 8, 4}` 用于 `log_had_size=12`：chunks/warp=2、warps/block=8、blocks/SM=4 | `:19-44`, `:740` |
| CTA 覆盖量 | `grid = num_chunks/(chunks_per_warp*warps_per_block)`，chunk 固定 256 元素 → N=4096 时 **1 CTA / 4096 元素**，256 线程，shared `2*8*128*4 = 8 KB` | `:666-697` |

**[C]** N=4096 的实际 stage/pass 数：`log_had_size=12`，pass 0 内 2 条 mma（16²=256），pass 1 内 1 条 mma（处理剩下的因子 16），共 **3 条 mma stage、2 个 pass、2 次 `__syncthreads`**。这与 `4096 = 16³` 一致。

**[C]** 输出是**归一化**的：16 点基例的 A-fragment 常量是 ±0.25（= `H16/4`；`fp16_1p[3] = 0x3400` 即 0.25，见 `:139-147` 与 `had_16_p1[3]` `:153-178`）。按常量反推每一级的增益都恰为 1：`0.25×4`、`0.5×2`、`0.3536×2√2`、`0.7071×√2`，所以任意 2 的幂尺寸的输出都是 `H_N/√N`。仓库自带的 `test.py:24-27` 正是以 `H/√size` 为参考，`test.py:91` 用 `atol=1e-2`（fp16）、`:97` 用 `5e-2`（bf16）。论文正文**从未提到归一化**。这一点对 Fastfood 很关键（§5.3）。

### 2.4 论文 vs 代码：三处需要留意的差异

1. **"只支持 fp16/bf16"在论文摘要里只体现为"FP16 or BF16 数值精度足够"，代码里是硬约束**（`static_assert`，`:94`）。论文附录 C 解释 bf16 只能用 FP32 累加、需要额外 `cvt`，因此比 fp16 略慢（`main.tex:352`）——代码 `:58-67` 正是这个实现。
2. **论文称 HadaCore 也"支持到 2^15"**，但 `had_size` 的闸门在 C++ 侧：`is_power_of_two(had_size) && had_size <= (1U<<15)`，且 `numel % 256 != 0` 会按**行** pad（`hadamard_transform.cpp:15-52`）。也就是说尺寸上限本身是 2^15，但"非 256 整数倍"的输入要走带 mask 的慢路径。
3. **论文 §2.3 把 Dao 的 "2 次 threadblock sync" 当作对比基线**（`main.tex:152`），但 HadaCore 自己在 N=4096 也要 2 次 barrier（`:262`、`:647`），而且论文没有给 HadaCore 的 barrier 数。**[I]** 该对比更像"stage 数少 → 同步点少"，不是"零同步"。

### 2.5 性能声明与实验条件

**[P]** 条件（`main.tex:220-233`、图注 `:281-317`）：

- GPU：**A100-PCIe**、**H100-PCIe**（各一张，非 SXM）。
- Hadamard size：128 … 32768；element count：512 … 33,554,432（2^9 … 2^25）；x 轴用元素数而非行数。
- dtype：主体 fp16（累加 fp16），附录 C 为 bf16（累加 fp32 后转 bf16）。
- 基线：Dao 库 pin 在 commit `d1a56ee`（`references.bib:52-60`）；附录 B 的改法（把 `out = empty_like(x)` 换成 `out = x`）暗示主表用的是 out-of-place 版本，但论文未明说。
- 端到端：Llama-3.1 8B + FP8 attention，5-shot MMLU：FP16 基线 65.38、FP8 无旋转 64.40、FP8+Dao 旋转 65.45、FP8+HadaCore 65.09（`main.tex:239-258`）。
- **论文没有给计时方法**（warmup/repeat/clock/是否锁频/L2 flush 均未描述），这是可复现性缺口；反倒是 HadaCore 自带的 `hadamard_transform/test.py:112` 注释提醒在 Nsight Compute 下要关 cache clearing。

**[P]** 汇总声明：A100 1.1–1.4×（峰值 3.5×），H100 1.0–1.3×（峰值 3.6×），相对 Dao（`main.tex:89`）。峰值出现在 size=128、约 8M 元素（A100 表 345.69%）。

**从 `result_imgs/A100_speedup_table.pdf` / `H100_speedup_table.pdf` 渲染读出的 N=4096 行**（单位：% of Dao 速度；[P]，末位可能 ±1）：

| element count | 4,096 | 262,144 | 1,048,576 | 4,194,304 | 8,388,608 | 16,777,216 | 33,554,432 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A100 | 132 | 128 | 155 | 186 | **198** | 141 | 119 |
| H100 | 106 | 112 | 135 | 150 | 163 | 177 | 108 |

**[I]** 读法：N=4096 这一档的收益是"1.1–2.0×"，不是摘要里的 3.5×；而且 16M/33M 元素时回落到 1.2–1.4×——那正是 HBM 带宽主导的区间（16.7M×2 B×2 ≈ 67 MB，A100 上几十 µs），任何实现都逼近 memcpy。A100 8M 处的凸起被论文归因于 in-place 优化（`main.tex:226`）；但附录 B 的表是"Dao 改 in-place 后相对 memcpy"，主表是否使用 in-place 基线论文未明说，因此这里只按表格读数记录，不把因果当作已证。

---

## 3. Dao-AILab `fast-hadamard-transform`

### 3.1 有没有对应论文？——结论：没有

查证路径与证据：

1. **[C]** HadaCore 的 `references.bib:52-60` 把它写成 `@misc{tridaofht, author={Tri Dao}, title={Fast Hadamard Transform in CUDA, with a PyTorch interface}, year={2024}, publisher={GitHub}, howpublished={\url{...}}, commit={d1a56ee...}}`——**只有 GitHub 条目，没有 arXiv/journal 字段**。若存在论文，这是最可能被引用的地方。
2. **[C]** arXiv API `search_query=au:"Tri Dao"`，返回 68 条，逐条标题中**没有**任何 fast Hadamard transform / FWHT 主题（返回的是 FlashAttention 1/2/3/4、Mamba、Monarch、Butterfly、QuIP# 相关等）。`all:"hadamard transform" AND all:cuda` 的检索也没有该库对应论文。
3. **[C]** 仓库 `README.md`（1,375 B）只有用法与"相对 memcpy 的倍数"，没有 paper 链接；tags `v1.0.0 … v1.1.0.post2`、releases 说明中也无论文引用。
4. **[C]** 大量第三方文献（如 HALO、ResQ、KV-cache 量化论文）都按 `Tri Dao. Fast hadamard transform in cuda, 2023. URL https://github.com/...` 引用——典型的**软件引用**格式。

**结论**：该库没有独立论文或技术报告。关于它算法结构的**唯一一手材料是代码本身**；HadaCore 论文 §2.4（`main.tex:138-152`）是唯一的第三方文字描述，且只描述了 fp16 情形（见 §3.3）。

### 3.2 代码事实（commit `d1a56ee`，2024-04-23）

`d1a56ee` 是 v1.0.4（2024-02-13）之后 3 个 commit（"Feats/add had 40 (#6)"），即 HadaCore 论文实际对标的快照。核心文件：

**`csrc/fast_hadamard_transform_cuda.cu`**（sha256 `ced42a91cbc989bb98ac02ae7f6bded76dcee7e2f23e2727965569f26ae18443`）

| 事实 | 位置 |
|---|---|
| `kNElts = 4`（fp32，即 `float4`）或 `8`（fp16/bf16，16 B）；`kNChunks = N/(kNElts*kNThreads)` | `:16-35` |
| shared 交换缓冲 `min(N*4, 32 KiB)`，`kNExchangeRounds = N*4/smem`（N>8192 时多轮） | `:31-34` |
| **1 个 CTA 处理 1 行**：`batch_id = blockIdx.x`，`grid = batch` | `:185-187`, `:235` |
| stage 顺序：线程内 `log2(kNElts)` → warp shuffle `log2(32)` → （多 warp 时）shared 交换 → warp 内 `log2(nWarps)` → 交换回 → 线程内转置后 `log2(kNChunks)` | `:189-226` |
| 线程内转置：把 `[kNChunks][kNElts]` 变 `[kNElts][kNChunks]`，再跑 radix-2 | `:201-226` |
| 线程数表：`log_N=11..15` 一律 256 线程 | `:263-273` |
| N=4096 具体值：256 线程、`kNElts=4`、`kNChunks=4`、smem 16 KB、**4 次 `__syncthreads`**（两次 `exchange_smem_pre` 调用，每次 2 次） | `:16-35`, `:195-199`, `fast_hadamard_transform_common.h:165-194` |
| 实例化：`float` / `at::Half` / `at::BFloat16` | `:424-426` |

**`csrc/fast_hadamard_transform_common.h`**（sha256 `e51345eb...`）

| 事实 | 位置 |
|---|---|
| `hadamard_mult_thread`：radix-2，索引 `lo=j&(stride-1); idx=(j-lo)*2+lo`，全 unroll | `:86-105` |
| `hadamard_mult_warp`：`__shfl_xor_sync(FULL_MASK, x, 1<<step)`，`sign*x + other` | `:107-124` |
| `load_input`：先判 `(c*blockDim.x+tid)*kNElts < dim` 再 16 B 向量读，其余清零（= 零填充到下一个 2 的幂） | `:128-143` |
| `store_output`：`out = x*scale` 后 16 B 向量写 | `:146-161` |
| `exchange_smem_pre`：注释明确 `XOR swizzle (new_col = col ^ row)` 防 bank conflict；`row_t = tid % nWarps, col_t = tid / nWarps` 实现转置 | `:165-194`（注释 `:174`） |

**约束与语义**：`fast_hadamard_transform.cpp:72-97` 要求 dtype ∈ {fp32, fp16, bf16}（`:14-31` 的 dispatch 宏）、`dim % 8 == 0`（`:94`）、`dim ≤ 32768`（`:95`），非 8 倍数先 pad（`:90`），`out = empty_like(x)` 即 **out-of-place**（`:97`），`scale` 默认 1.0 → **未归一化**（对应 `x @ H_dim`）。`interface.py:30-42` 说明 `dim` 不是 2 的幂时"零填充到下一个 2 的幂"，与本地 `N = next_power_of_2(d)` 的语义一致。

**额外发现（对本地有用）**：`csrc/fast_hadamard_transform_special.h` 有 12/20/28/40 点的**显式 ±1 小矩阵**（如 `hadamard_mult_thread_12`，`:12-28` 直接把 12×12 的 ±1 展开成 144 条加减），配套 `fast_hadamard_transform_12N/20N/28N/40N_cuda` 处理 `12·2^k`、`20·2^k` 这类尺寸（Llama 的 12288/28672 等）。这是"非 2 的幂 + 小素数因子"的另一条工程路线，与 Fastfood 的 `N=next_pow2(d)` 语义不同，暂不适用。

### 3.3 HadaCore 论文对 Dao 的描述 vs 代码

| 论文说法（`main.tex`） | 代码事实 | 差异 |
|---|---|---|
| "每线程 8 个元素"（`:142`） | `kNElts` 在 fp32 为 4、fp16/bf16 为 8，但总量还需乘 `kNChunks`（`:16-35`） | 若论文指总元素数，则与代码不符：N=4096 时两种 dtype 都是 16 元素/线程；若指 16 B 向量宽度，则只有 fp16/bf16 是 8 |
| "15 iterations with only 2 threadblock syncs, up to 2^15"（`:152`） | N=4096：4 次 `__syncthreads`；N≥16384 时 exchange 有 2/4 轮 → 8/16 次 | "2 syncs" 只在 `N*4 ≤ 32 KiB` 且只数一次 exchange 时成立 |
| "up to 256 threads per row"（`:142`） | `log_N=11..15` 均为 256 线程（`:263-273`） | 一致 |
| "右乘 Hadamard、按行并行"（`:142`） | `grid = batch`，1 CTA/行（`:185-187`） | 一致 |
| 未提 | `dim ≤ 32768`、`dim % 8 == 0`、非 2 的幂按 8 对齐后再零填充 | 论文未提尺寸约束 |

**[I]** 这些差异对移植很重要：HadaCore 的"基线"是 fp16 版的 Dao；本地要对比的是 **fp32 版 Dao**。N=4096/256 线程时，fp32 的 `kNElts=4,kNChunks=4`，即每线程总计 16 个 float，stage 分解为 `2+5+3+2=12`；fp16 的 `kNElts=8,kNChunks=2`，同样是 16 个元素，分解为 `3+5+3+1=12`。必须区分向量宽度、chunk 数和每线程总寄存器数据量。

---

## 4. 设计取舍对比

| 取舍点 | HadaCore | Dao | 谁更适合本地的 FP32 + 消费级卡 |
|---|---|---|---|
| 算术强度 | 每元素 4·log2 N 次 FLOP（2× radix-2），换来 8× Tensor Core FLOPS | 2·log2 N，纯 CUDA core | **Dao**：3090/4090 没有 FP32 Tensor Core；TF32 只有 10-bit 尾数，不能用于"FP32 精确"场景 |
| 基例 | 16 点（一次吃 4 个 stage） | 2 点（但线程内一次 2–3 个 stage + warp 一次 5 个） | 平手；关键不是基例大小，而是 **barrier 数** |
| 同步 | N=4096：2 barrier | N=4096：4 barrier | HadaCore 略优，但依赖 Tensor Core |
| shared 缓冲与交换 | 8 KB/CTA 缓冲 | 16 KB 缓冲；进入/换回两次 exchange，N=4096 合计约 64 KB shared 读写 | Dao 的交换次数远少于本地逐 stage 往返，但缓冲大小不等于总流量 |
| 寄存器转置 | `movmatrix.m8n8.trans.b16`（16-bit 专用） | 纯 shuffle + 索引（dtype 无关） | **Dao**：FP32 可直接照搬 |
| 归一化 | 折进 mma 常量 | 显式 `scale` | **Dao**：语义更接近 Fastfood 的未归一化 `H` |
| 并行度 | 1 CTA/4096 元素 | 1 CTA/行 | 两者在 N=4096 都是 256 线程/行；本地是 `(B,K)` 网格，并行度高 16× |
| 尺寸 | 2 的幂 ≤2^15，`numel%256==0` | ≤32768，`%8==0`，任意 dim 零填充 | Dao 的约束与本地 `N∈[32,32768]` 更贴合 |

**[I]** 结论：HadaCore 的收益来自"用 Tensor Core 把 4 个 stage 折成 2 条指令"，这在 FP32 上不存在；Dao 的收益来自"**把 stage 从 shared 搬到寄存器和 warp shuffle，跨 warp 转置只需进入/换回两次 shared exchange**"，这是 dtype 无关的算法级优化，才是可迁移的部分。

---

## 5. 对本地 FP32 Fastfood 的可迁移性

本地基线（供对照）：`csrc/common.cuh:17-37` 的 `fwht_shared` 先做 stride 1/2 两级（`float4`），随后 `for (stride=4; stride<n; stride<<=1)` **每个 stage 一次 `__syncthreads()`**（`:35`）；N=4096 时 512 线程（`common.cuh:151-153`）→ 每线程 8 个 float，即 **2 个寄存器 stage + 10 个 shared stage + 11 次 barrier**，每个 block 调两次（`common.cuh:118`、`:124`）→ **22 次 barrier、20 次 shared 往返**。`fastfood_fwht.cu:70-83` 是独立 FWHT 的 1 CTA/行版本（16 KB shared）。

### 5.1 建议迁移

**M1. 跨 warp shared 转置 + warp shuffle 的 stage 分解（Dao，已完成原型但未采用）**
对 N=4096/512 线程/8 float 每线程：3 个寄存器 stage（stride 1,2,4）→ 5 个 `__shfl_xor_sync` stage（stride 8…128）→ shared exchange → 4 个 warp-bit stage（stride 256…2048）→ shared exchange 换回 → 0 个 chunk stage。合计 12 stage、**4 次 barrier**；每次 exchange 写读各 16 KiB，两次合计 **64 KiB/FWHT**。
相对基线，每 FWHT 的 barrier 从 11 降为 4，stage 相关 shared 流量从 352 KiB 降为约 64 KiB。**[I]** 若在 Fastfood 中保留寄存器数据、只在第一次变换后写 shared 供 `Pi` gather，再读回寄存器做第二次变换，整块静态 shared 流量可估算为约 160 KiB（两次 exchange 共 128 KiB + `Pi` 前写/读 32 KiB），但需额外 shuffle、寄存器和索引成本，不能直接换算成延迟。独立 FWHT 包含 global 输入输出，且 390 GB/s 并非 3090 峰值，不能据此声称它已带宽受限，也不能用它外推 fused 内部 FWHT 的成本。
实现要点：`exchange_smem_pre` 的 `row_t = tid % nWarps, col_t = tid / nWarps` 转置 + `col ^ row` swizzle（`fast_hadamard_transform_common.h:165-194`）。

**M2. XOR swizzle 只用于结构化转置，不是随机 `Pi` 的通用解法**
Dao 的 swizzle 针对固定转置访问（`fast_hadamard_transform_common.h:174`）。本地 `Pi` gather（`common.cuh:119-122`）是随机下标读 shared；XOR 只会重排 bank 编号，不能保证降低随机排列的冲突。应在 M1 的交换布局中使用并 A/B，而不是把它当作 `Pi` 的低成本通用优化。

**M3. 消除 per-stage barrier 的"最后一段"：线程内 chunk 转置（Dao `:201-226`）**
如果保持 256 线程（N=4096 时总计 16 float/线程），可用 `[kNChunks][kNElts] → [kNElts][kNChunks]` 的寄存器转置把最后 `log2(kNChunks)` 个 stage 收回线程内。只要 `N*4 ≤ 32 KiB`，chunk 数不会增加 exchange 轮数；跨 warp 过程仍包含进入和换回两次 exchange。

**M4. 就地/单缓冲（HadaCore 附录 B，`main.tex:319-348`）**
论文把 Dao 的 `out = empty_like(x)` 改成 `out = x` 后，大 tensor 有明显收益（`main.tex:322` 的 L2 论证：16M 元素 fp16 = 32 MB，源+目的 64 MB > A100 40 MB / H100 50 MB L2）。附录 B 与主表的基线口径不能混读。
对本地：fused 路径收益有限；独立 `fastfood_fwht`（`fastfood_fwht.cu:64`）可加 in-place 变体，减少分配和源+目的的 cache 占用，**但理论 HBM 读写量仍是读 N、写 N，不会减半**。RTX 3090 的 B=256 输入为 4 MiB，输入+输出为 8 MiB、超过 6 MiB L2；in-place 后 4 MiB 的占用可能改善 cache 命中，这才是值得 A/B 的原因。

**M5. 按 N 做编译期特化 + `__launch_bounds__`（两者）**
HadaCore 和 Dao 都把尺寸/配置模板化。本地 N 是运行时参数，`fwht_shared` 的 stride 循环无法完全展开。**[I]** 为 N=4096 单独实例化可让 stage 全展开、索引常量化，并明确限制寄存器目标；应与 M1 和下面的 radix-4 路线分别组合测试。

**M6.（低优先级）`cp.async` 与 L2 策略**
HadaCore 用 `cp.async` + `evict_first`（`:109-136`）。本地 sign-load 需要读时乘 ±1，`cp.async` 只能搬运不能变换；X 会被 K=16 个 block 复用，参数也会跨 row 复用，`evict_first` 可能有害。**[I]** 不应直接照搬，先用计数器或 A/B 确认各类数据的复用周期。

### 5.2 本地原型与微基准实测

**radix-4 + 阶段融合（临时目标专用原型）**：RTX 3090/sm_86、CUDA 12.6、FP32、`B=256,N=4096,K=16,D=65536`、block-major/512 threads，warmup=20、repeat=100、CUDA events median。原型是独立临时 CUDA 可执行文件，未改项目源码，测试后已删除。

| 临时 A/B | 当前算法 | radix-4 + 融合 |
|---|---:|---:|
| transform 延迟 | 330.75 µs | **246.78 µs（1.340×）** |
| registers | 37 | **40** |
| STACK / LOCAL | 0 / 0 | **0 / 0** |
| 与当前算法逐元素比较 | 基准 | **16,777,216 个输出全部逐位一致** |

改动仅包括：sign-load 与首个 H4 融合；用 `float2` 承载 radix-4，把 stride 4…2048 的 10 轮 shared stage 合为 5 轮；`Pi/G` 与第二次首个 H4 融合并使用 `int4/float4` 参数读；用 `__fmul_rn` 明确保留乘法舍入边界。最后一轮 FWHT 与 cosine **尚未**融合。静态计数为 shared **768→384 KiB/(row,block)**、barrier **24→12**。不强制 `__fmul_rn` 时，编译器会把 `G` 乘法与后续加法合成 FFMA：结果为 255.98 µs、最大绝对差 `1.69e-7`，虽仍很小，但不再逐位一致。

边界：原型当时只验证对齐的 `d=N=4096`、B=256、显式 transform，因此 1.340× 不能直接写成全场景加速。随后该算法已合入对齐 N=4096 的 block-major transform/reduce/apply 和独立 FWHT，保留非对齐与通用 N 回退；64 项 pytest 通过，并补测 B=64/128/256。最终库内数字与原型不同，应以 `README.md` 和优化后 JSON 为准；RTX 4090 仍未实测。进一步融合末级与 cosine/dot 可把静态模型降到约 352 KiB、11 barrier，但尚未实现，必须重新检查寄存器和 occupancy。

**Dao 风格完整 block A/B（后续实测）**：在同一临时 harness、同一轮 radix-4 为 241.66 µs 时，未优化标量交换的 512-thread 版本为 586.75 µs；采用官方 `float4 + row_t/col_t + XOR swizzle` 后为 420.86 µs；改成官方 N=4096 的 256 threads、16 floats/线程、4 chunks 后为 **336.90 µs（radix-4 的 0.717×）**。两种交换实现及两种线程配置都与 radix-4 逐位一致；256-thread 版本为 48 registers、STACK/LOCAL=0。结论是完整 Fastfood block 中 shuffle、交换和寄存器成本超过 shared 节省，**不采用 Dao 路线，保留 radix-4**。

**cosine 微基准**：当前 cubin 的 SASS 没有 `MUFU`，标准 `cosf` 主路径是范围约化 + 多项式 FFMA，而不是直接 `MUFU.COS`。但 16.78M features 的临时 A/B 显示：逐 feature 物化输出时 `cosf=165.74 µs`、`__cosf=165.89 µs`（约 1.0×）；只做归约输出时为 `84.85→79.87 µs`（**1.062×**）。`[-4π,4π]` 上 fast 版本相对标准版最大绝对差约 `1.25e-6`，这不覆盖任意 gamma 的大参数。因此 `__cosf` 只能是可选精度/性能开关，不是当前主优化方向，更不应全局开启 `--use_fast_math`。

**reduce/apply 的实施结果**：reduce R-row tile 已从 `(R+2)N` 改为逐行 sign-load、只保留 `work/permuted/accumulator` 的 `3N`。目标 N=4096 时，R=2 从 64 降至 48 KiB，R=4 从 96 降至 48 KiB，每 R 行只做一次 atomicAdd；tiled kernel 为 34 registers、STACK/LOCAL=0。R=1 仍在三个 batch 上最快，所以默认不变；R=2/4 的默认 threads 已从 1024 改为实测更好的 512。最终 fused 加速仍为 1.13–1.33×，未达到 2×，主体 FWHT/cos 仍是后续优化重点。

### 5.3 不能直接迁移

| 项 | 原因 |
|---|---|
| `mma.m16n8k16` + Hadamard A-fragment | 代码硬约束 fp16/bf16（`hadamard_transform_cuda.cu:94`）。3090/4090 上唯一的 Tensor Core "类 FP32" 路径是 TF32（10-bit 尾数），会引入额外输入舍入，不能保持当前 FP32 结果；本项目明确要求 FP32 语义 |
| radix-16 基例本身 | 论文自己承认 FLOP 是 radix-2 的 2 倍（`main.tex:209`），其算术优势依赖 ~8× Tensor Core FLOPS。纯 CUDA core 上虽也可能减少交换，但额外 FLOP 必须重新做收益/成本实验，不能直接照搬 |
| `movmatrix.sync.aligned.m8n8.trans.b16` | 16-bit 专用指令，无 FP32 等价物；FP32 只能用 shuffle 或 shared 转置（M1 已覆盖） |
| Hadamard 常量折入归一化 | HadaCore 输出 `H/√N`（§2.3），本地需要未归一化 `H`（README:13）。若迁移这个思路，需把 `1/√N` 还原并并入 `1/(σ√N)` 与 `sqrt(2/D)`；数学上可行，但会失去"常量即矩阵"的省寄存器优势 |
| Hopper 相关 | HadaCore **没有**用 TMA/wgmma，且论文自述 H100 结果更差、开发聚焦 pre-Hopper（`main.tex:232`）。这对 3090/4090 是**好消息**（sm_86/89 正是其目标），但也意味着没有 Hopper 经验可借 |
| shape/语义 | 两者都是"独立张量的单次变换"；Fastfood 一个 block 是 `H G Π H`（两次不同对角/置换）+ 16 个 block 共享 X。直接调用库会插入 global 往返：B=256/N=4096 的 X 是 4 MiB，32 次调用 = 256 MiB ≈ 287 µs @935 GB/s，已接近优化前 fused 的全部 320 µs。**只能借分解思路，不能借调用边界** |

### 5.4 后续仍需研究的问题

1. 末级 FWHT 与 cosine/dot 融合能否在保持 3 CTA/SM、无 spill 的前提下继续提速；静态流量收益不等于实际收益。
2. 优化后 kernel 的 shared、shuffle、cosine、atomics 和 HBM 占比仍需可信 profiler；当前 ncu 阻塞，不能填写百分比。
3. reduce 的 deterministic split-reduction 是否值得额外 workspace 和第二趟归约，需要与当前 atomic 版本做精度、显存和延迟对照。
4. Dao 路线在完整 Fastfood block 上已完成两组交换实现和两组线程配置的 A/B，均慢于 radix-4，不再列为当前优化主线。

---

## 6. 论断分级与不确定性

**已确证（可直接引用）**

- HadaCore 论文 = arXiv:2412.08832v1，2024-12-12，单版，cs.DC，无 journal ref；TeX 源码可下载并已逐行阅读。
- HadaCore 代码只支持 fp16/bf16，16×16 基例、2 条 mma、2 个 pass、N=4096 时 2 barrier/8 KB shared/256 线程/1 CTA per 4096 元素。
- Dao 库无独立论文；唯一一手材料是代码；commit `d1a56ee` 的对标关系来自 HadaCore 的 bib。
- Dao 代码 fp32 的 `kNElts=4`；N=4096 时 `kNChunks=4`、总计 16 float/线程、1 CTA/行、4 次 `__syncthreads`、16 KB shared 缓冲、输出未归一化。
- 本地 `fwht_shared` 每 stage 一次 barrier，N=4096 时 11 次/transform；完整 block 加上 sign 和 permutation 为 24 次。
- 优化后 64 项 pytest 在本机全部通过；默认 transform/reduce/apply 仍以 512 threads 和单 row reduce 为最佳配置。
- 临时 radix-4 + 融合原型在目标 B=256 上取得 1.340×、40 regs、无 spill、全部输出逐位一致；算法已合入库，最终全库基准见 `README.md` 和优化后 JSON。
- Dao 官方 256-thread/4-chunk 完整 block 原型为 336.90 µs，慢于同轮 radix-4 的 241.66 µs，输出逐位一致；未采用。

**推断（未实测，需 ncu 或 A/B 验证）**

- 末级 FWHT 与 cosine/dot 融合可能继续减少 shared，但实际寄存器/occupancy 代价未知。
- in-place 可能通过减少 cache 占用改善独立 FWHT，但不会减少理论 HBM 读写次数。
- `Pi` gather、cosine 和 atomics 的硬件占比仍未量化；随机 `Pi` 不能靠 XOR swizzle 普遍消除冲突。

**已知不确定/无法核验**

- 论文性能表的末位数字来自 PDF 图像渲染（无文本层），可能有 ±1 误差；绝对值（µs）未采用。
- 论文未描述计时方法（warmup/重复/锁频/L2 flush），因此其加速比不能与本地 benchmark 直接比较。
- 论文对 Dao 的描述是 fp16 视角；其"2 syncs"与代码不符（§3.3），不能把论文的基线描述当代码事实。
- HadaCore 的归一化是从常量与自带 test 反推的（论文正文未声明）；若后续版本改动常量，该结论需重验。
- 本机 Nsight Compute 不可用（README:200），所有硬件归因均未量化。

---

## 附录 A：复现命令

```bash
# 1) 论文与 TeX 源码（本机需 --ssl-no-revoke）
curl -sSL --ssl-no-revoke -o hadacore-src.tar.gz https://arxiv.org/e-print/2412.08832
mkdir hadacore-src && tar -xzf hadacore-src.tar.gz -C hadacore-src
sed -n '97,265p' hadacore-src/main.tex          # 算法与 FLOP 论证
sed -n '218,365p' hadacore-src/main.tex         # 结果、in-place、bf16 附录

# 2) HadaCore 代码（论文脚注路径，已重定向到 meta-pytorch）
curl -sSL --ssl-no-revoke -o ht.cu \
  https://raw.githubusercontent.com/meta-pytorch/applied-ai/2391954b19988bd76cf3c2ea84c1ce74b68d568b/kernels/cuda/inference/hadamard_transform/hadamard_transform_cuda.cu

# 3) Dao 代码（论文 bib 的 pin）
curl -sSL --ssl-no-revoke -o dao.cu \
  https://raw.githubusercontent.com/Dao-AILab/fast-hadamard-transform/d1a56eee9d502e67faacf61b7b947180d66b32a0/csrc/fast_hadamard_transform_cuda.cu

# 4) 结果表（无文本层，只能渲染阅读）
pdftoppm -r 150 -png hadacore-src/result_imgs/A100_speedup_table.pdf /tmp/a100
```

## 附录 B：关键行号索引

HadaCore（commit `2391954`，路径前缀 `kernels/cuda/inference/hadamard_transform/`）：

- `hadamard_transform_cuda.cu:19-44` 启动配置表；`:47-83` mma/movmatrix；`:90-94` 模板与 dtype 闸门；`:109-136` cp.async + L2 策略；`:138-244` Hadamard fragment 生成；`:252-320` 两个 pass 与 pass 边界；`:494-512` mma 循环；`:601-658` 合并写回；`:666-746` 启动与尺寸分派。
- `hadamard_transform.cpp:15-52` 尺寸/dtype 约束与 in-place 形参；`test.py:24-27` 归一化参考、`:91`/`:97` 容差。

Dao（commit `d1a56ee`）：

- `csrc/fast_hadamard_transform_cuda.cu:16-35` traits；`:153-229` kernel 主体；`:231-274` 启动与 `log_N` 分派；`:424-426` 三种 dtype 实例化。
- `csrc/fast_hadamard_transform_common.h:86-124` 线程内/warp 内 radix-2；`:128-161` 向量化 load/store；`:165-194` shared 交换与 XOR swizzle。
- `csrc/fast_hadamard_transform.cpp:72-97` 尺寸约束、padding、`empty_like`。
- `csrc/fast_hadamard_transform_special.h:12-28` 12 点显式矩阵（非 2 的幂路线）。
