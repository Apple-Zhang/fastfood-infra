# Fastfood + PyTorch Softmax 分类 Demo

本目录展示如何把 `fastfood` 接入 PyTorch：

1. 用 `torch.Tensor` 作为输入/输出调用 Fastfood RBF 随机特征。
2. 在固定 Fastfood 特征之上训练一个 softmax 多分类线性模型。
3. 在 `F:\dataset` 下的 MNIST 与 CIFAR-10 上完成训练、验证、测试全流程。

## 文件说明

- `train_softmax.py`：训练脚本。
- `results/`：运行后生成的目录，包含每个实验的 `results.json` 与 `best_model.pt`。

## 环境要求

- Python 3.10+
- PyTorch 2.x CUDA build
- `fastfood` CUDA 扩展已编译（项目根目录下已有 `_C.cp312-win_amd64.pyd`）
- 数据集位于 `F:/dataset/MNIST` 与 `F:/dataset/cifar`（脚本默认）

## 运行方式

在项目根目录执行：

```bash
# MNIST：D=32768，gamma=0.01，默认 30 epochs
python demo/train_softmax.py --dataset mnist

# CIFAR-10：D=32768，gamma=0.005，100 epochs（验证集早停 patience=10）
python demo/train_softmax.py --dataset cifar10 --gamma 0.005 --epochs 100
```

常用参数：

```bash
python demo/train_softmax.py \
  --dataset mnist               # mnist | cifar10 \
  --D 32768                     # Fastfood 特征维度 \
  --gamma 0.01                  # RBF gamma \
  --batch-size 256              # 默认 256 \
  --lr 1e-3                     # Adam 学习率 \
  --epochs 30                   # 最大 epoch 数 \
  --patience 10                 # 验证集早停耐心 \
  --output-dir demo/results     # 结果保存目录
```

## 实现说明

### PyTorch 包装层

`fastfood/torch_layer.py` 提供两个 `nn.Module`：

- `FastfoodFeature(d, D, gamma, seed, device)`
  - 接收任意图像张量 `[B, ...]`，内部 `reshape` 为 `[B, d]`。
  - 自动保证输入为 `float32`、` contiguous`、与 Fastfood 参数同设备。
  - 调用 `fastfood_transform` 输出 `[B, D]` 的 `torch.Tensor`。
  - Fastfood 随机参数固定，不参与反向传播。

- `FastfoodSoftmaxClassifier(d, D, num_classes, gamma, ...)`
  - `nn.Sequential(FastfoodFeature, nn.Linear(D, num_classes))`。
  - 输出 logits，可直接喂给 `nn.CrossEntropyLoss`（内部含 softmax）。

### 训练流程

- 从 torchvision 加载 MNIST / CIFAR-10。
- 训练集按 9:1 拆分为训练/验证（固定 seed）。
- 优化器：Adam，仅更新最后的 `nn.Linear` 分类器参数。
- 每个 epoch 记录训练 loss/acc 与验证 loss/acc；保存验证集最优模型。
- 最终加载最优模型评估官方测试集。

## 加速说明

- Fastfood 特征通过项目根目录下的 CUDA 扩展计算，避免显式构造 `[D, d]` 投影矩阵。
- 当前 demo 采用 `fastfood_transform` 物化 `Phi`（形状 `[B, D]`），再接 `nn.Linear` 做分类，代码最直观。
- 如需进一步降低显存/计算，可把 logits 计算改为 `fastfood_apply(X, W[:, c], params) + b_c`，即不物化 `Phi` 直接计算 `Phi @ W`。项目根 `README.md` 与 `fastfood/api.py` 中均提供了 `fastfood_apply` / `fastfood_reduce` 接口。

## 预期结果（D=32768）

| 数据集 | d | N | K | gamma | 测试准确率 |
|---|---|---|---|---|---|
| MNIST | 784 | 1024 | 32 | 0.01 | ~97.5% |
| CIFAR-10 | 3072 | 4096 | 8 | 0.005 | ~54.4% |

> CIFAR-10 结果受限于“原始像素 + 线性 softmax 回归”这一基线设定；如需更高精度，可配合数据增强、输入归一化、调整 gamma/D、或加入权重衰减。

## 相关文档

- 项目根 `README.md`：Fastfood 数学约定、CUDA kernel 实现细节、benchmark 与加速分析。
- `benchmarks/hadamard-transform-research.md`：FWHT 优化探索笔记。
