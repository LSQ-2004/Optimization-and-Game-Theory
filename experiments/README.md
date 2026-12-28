# AdamW 仿真实验代码与结果

本目录包含课程论文《AdamW 优化算法的原理、收敛性分析与实验研究》第五章的全部仿真代码、原始数据和图表。实验围绕三个问题展开：

1. 在二维各向异性二次函数上观察 Adam、Adam+L2 与 AdamW 的参数演化差异；
2. 在 CIFAR-10 上比较三种优化器的训练表现与泛化表现；
3. 考察权重衰减系数对 Adam+L2 与 AdamW 的影响。

所有报告的数字均来自本目录中实际运行产生的 `metrics.csv`、`metrics.json` 和 `summary.csv`，没有手工填入或修改结果。更简要的完成情况、环境、结果位置和遗留问题见 `EXPERIMENT_REPORT.md`。

## 1. 运行环境

论文实验在以下环境完成：

| 项目 | 版本/配置 |
|---|---|
| 操作系统 | Windows 11 10.0.26300 |
| CPU | Intel64 Family 6 Model 154 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU，4 GB 显存 |
| Python | 3.12.3 |
| PyTorch | 2.6.0+cu118 |
| torchvision | 0.21.0+cu118 |
| CUDA | 11.8 |
| NumPy | 2.3.2 |
| pandas | 2.2.3 |
| matplotlib | 3.10.7 |
| TeX Live | 2026（XeLaTeX） |

本机系统 Python 的 matplotlib 3.9.2 与 NumPy 2.3.2 存在 ABI 不兼容问题，因此把 matplotlib 3.10.7 安装到了项目本地的 `experiments/.pydeps`。`common/plotting.py` 会在导入 matplotlib 前把该目录加入 `sys.path`，无需修改系统环境。

如需重建环境：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

CUDA 版本的 PyTorch 请根据本机 CUDA 版本从 PyTorch 官方索引安装；上表中的 `torch 2.6.0+cu118` 是本机实际版本。

## 2. CIFAR-10 数据

数据来自 CIFAR-10 官方压缩包：

```text
https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
```

实际使用的压缩包大小为 170,498,071 字节，SHA-256 为

```text
6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce
```

在本机环境里，系统证书存储导致 `curl`/`Invoke-WebRequest` 的 TLS 握手失败，因此使用 `experiments/data/download_cifar.py` 通过可用的本地代理下载官方压缩包，再用 `tar -xzf` 解压。数据目录结构为：

```text
experiments/data/
├── cifar-10-python.tar.gz
└── cifar-10-batches-py/
    ├── batches.meta
    ├── data_batch_1 ... data_batch_5
    ├── readme.html
    └── test_batch
```

训练代码仍通过 `torchvision.datasets.CIFAR10` 读取官方文件。若换到网络和证书正常的机器，可以在 `train.py` 中加 `--download`，让 torchvision 自动下载。

## 3. 目录结构

```text
experiments/
├── README.md
├── requirements.txt
├── EXPERIMENT_REPORT.md
├── copy_results_to_paper.py
├── common/
│   ├── metrics.py
│   ├── plotting.py
│   ├── seed.py
│   └── utils.py
├── data/
│   ├── download_cifar.py
│   └── cifar-10-batches-py/
├── experiment1_quadratic/
│   ├── main.py
│   ├── optimizer.py
│   ├── plots.py
│   ├── validate.py
│   └── results/
├── experiment2_cifar10/
│   ├── config.py
│   ├── dataset.py
│   ├── fast_data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_all.py
│   ├── plots.py
│   └── results/
└── experiment3_weight_decay/
    ├── main.py
    ├── plots.py
    ├── check_lambda_zero.py
    └── results/
```

## 4. 实验一：二维二次函数

目标函数为

```text
f(x, y) = 0.5 * (x^2 + 100 * y^2),   theta_0 = (5, 5).
```

三种算法的参数设置完全相同：学习率 0.05，`beta1=0.9`，`beta2=0.999`，`eps=1e-8`，迭代 500 步，权重衰减系数 0.1。Adam+L2 的增广目标为 `f(theta) + 0.5*lambda*||theta||^2`，其梯度在进入矩估计前加上 `lambda*theta`；AdamW 的矩估计只使用原始梯度，参数收缩单独执行。

运行：

```bash
python experiments/experiment1_quadratic/validate.py
python experiments/experiment1_quadratic/main.py
```

`validate.py` 把手工实现的 Adam 和 AdamW 与 `torch.optim.Adam`、`torch.optim.AdamW` 逐步比较，结果保存在 `results/optimizer_validation.json`。`main.py` 保存每一步的 `trajectories.csv`、各算法的逐步 CSV、最终 `summary.csv/json`，并生成图 5-1 至图 5-3。

## 5. 实验二：CIFAR-10 图像分类

模型为适配 32×32 输入的 ResNet-18：第一层卷积改为 3×3、stride=1，移除 ImageNet 版本的初始最大池化，最后输出 10 类。三种算法共用同一份初始化权重（按随机种子保存到 `results/_initializations/`），并使用相同的数据顺序、数据增强、学习率调度和随机种子。

训练设置：

| 参数 | 设置 |
|---|---|
| 数据集 | CIFAR-10，50,000 训练 / 10,000 测试 |
| 网络 | ResNet-18（CIFAR 版本） |
| 训练轮数 | 30 |
| Batch Size | 128 |
| 初始学习率 | 0.001 |
| `beta1` / `beta2` | 0.9 / 0.999 |
| `eps` | 1e-8 |
| Weight Decay | 1e-4 |
| 学习率调度 | CosineAnnealingLR，逐 Epoch 更新 |
| 随机种子 | 42、123、2026 |
| 数据增强 | RandomCrop(32, padding=4) + RandomHorizontalFlip |
| 权重衰减范围 | 仅作用于 `ndim > 1` 的权重，bias 与 BatchNorm 参数不衰减 |

三种算法的实现区别：

- **Adam**：`torch.optim.Adam`，`weight_decay=0`，不使用 L2。
- **Adam+L2**：`torch.optim.Adam`，`weight_decay=0`；在每个 batch 的交叉熵损失上显式加入 `0.5 * lambda * sum(||W||^2)`，再反向传播。
- **AdamW**：`torch.optim.AdamW`，对权重参数设置 `weight_decay=lambda`，对 bias/BatchNorm 设置 0；交叉熵损失中不加入 L2。

没有使用 `torch.optim.Adam(weight_decay=lambda)` 来代表 Adam+L2，因为该参数在当前 PyTorch 中是把 `lambda*theta` 加到梯度里的耦合实现；论文中的 Adam+L2 使用显式损失项，定义更清楚。

每个 Epoch 结束后，在 `model.eval()` 模式下对**未做数据增强**的训练集和测试集分别计算交叉熵损失与准确率。`Training Loss` 报告的是交叉熵，`train_l2_penalty` 单独记录 `0.5*lambda*sum(||W||^2)`；`train_objective` 对 Adam+L2 等于交叉熵加 L2 项，对 Adam 和 AdamW 等于交叉熵。Generalization Gap 定义为训练准确率减测试准确率，单位均为百分比。

运行全部 9 个正式 run：

```bash
python experiments/experiment2_cifar10/run_all.py \
  --epochs 30 \
  --seeds 42 123 2026 \
  --methods adam adam_l2 adamw \
  --deterministic \
  --num-workers 0 \
  --plots
```

`--resume` 可以跳过已经完成的 run。`--overwrite` 会重新运行已存在的 run。正式结果保存在 `experiment2_cifar10/results/seed_<seed>/<method>/`，汇总文件为 `results/summary.csv`、`results/summary.json`、`results/curves_mean_std.csv`、`results/final_metrics_per_seed.csv` 和 `results/table5_1.tex`。

### 关于数据加载

正式 run 使用 `fast_data.py` 的内存张量管线：仍然通过 `torchvision.datasets.CIFAR10` 读取官方数据，但把图像、标签和随机数生成器放在设备上，用向量化的 `gather` 实现逐图像随机裁剪和水平翻转。这样做是因为在本机 4 GB 显存的笔记本 GPU 上，主进程 PIL 解码和逐样本变换会成为主要瓶颈；它与 `dataset.py` 的 torchvision 管线使用相同的均值、方差和增强类型。

`--loader torchvision` 可切换回标准 DataLoader 管线。由于当前运行环境禁止子进程命名管道，`num_workers>0` 会失败，所以正式 run 使用 `--num-workers 0`。在允许 multiprocessing 的机器上可以增大该值。

### 确定性

正式 run 使用 `--deterministic`，启用 cuDNN 确定性算法并固定 Python/NumPy/PyTorch/CUDA 随机种子。1 个 Epoch 的预实验验证了在 `lambda=0` 时 Adam+L2 与 AdamW 在相同种子下的训练损失、训练准确率、测试损失和测试准确率一致。若使用 `--deterministic` 之外的模式，cuDNN 算法选择会带来细微数值差异，不建议用于正式比较。

## 6. 实验三：权重衰减系数敏感性

实验三复用实验二的 `train.py`，设置

```text
lambda in {0, 1e-5, 1e-4, 1e-3, 1e-2}
```

比较 Adam+L2 与 AdamW，其余网络结构、数据划分、优化器参数、增强方式和调度保持一致。正式设置为 10 个 Epoch、随机种子 42；每个 lambda 单独运行两个算法。

运行：

```bash
python experiments/experiment3_weight_decay/main.py \
  --epochs 10 \
  --seeds 42 \
  --lambdas 0 1e-5 1e-4 1e-3 1e-2 \
  --deterministic \
  --num-workers 0 \
  --plots
```

输出在 `experiment3_weight_decay/results/lam_<value>/seed_42/<method>/`，汇总为 `results/summary.csv`、`results/summary.json`、`results/table5_2.tex` 和图 5-8、图 5-9。`check_lambda_zero.py` 会逐 Epoch 比较 `lam_0` 下 Adam+L2 与 AdamW 的指标；若实现一致，差异应在数值精度以内。

## 7. 图表与论文文件

实验脚本自动生成：

- 图 5-1：`experiment1_quadratic/results/fig5_1_trajectories.pdf`
- 图 5-2：`experiment1_quadratic/results/fig5_2_objectives.pdf`
- 图 5-3：`experiment1_quadratic/results/fig5_3_param_norm.pdf`
- 图 5-4：`experiment2_cifar10/results/fig5_4_train_loss.pdf`
- 图 5-5：`experiment2_cifar10/results/fig5_5_test_acc.pdf`
- 图 5-6：`experiment2_cifar10/results/fig5_6_test_loss.pdf`
- 图 5-7：`experiment2_cifar10/results/fig5_7_train_test_acc.pdf`
- 图 5-8：`experiment3_weight_decay/results/fig5_8_wd_test_acc.pdf`
- 图 5-9：`experiment3_weight_decay/results/fig5_9_wd_gap.pdf`

论文使用的副本位于 `AdamW_Paper/figures/`。表格片段 `table5_1.tex` 和 `table5_2.tex` 也由脚本生成。实验完成后运行 `python experiments/copy_results_to_paper.py`，可以把全部图片和表格片段复制到论文工程。

## 8. 结果文件说明

每个 run 目录包含：

| 文件 | 说明 |
|---|---|
| `config.json` | 参数、设备、随机种子、模型/优化器设置和运行环境 |
| `metrics.csv` | 每个 Epoch 的训练损失、训练准确率、测试损失、测试准确率、泛化间隙、学习率、耗时等 |
| `metrics.json` | 完整历史、最终指标、最佳指标和配置 |
| `final_metrics.json` | 最后一个 Epoch 的指标 |
| `best_metrics.json` | 最佳测试准确率对应的指标 |
| `best.pt` | 最佳测试准确率 checkpoint |
| `last.pt` | 最后一个 Epoch checkpoint |
| `train.log` | 运行日志 |

汇总文件：

| 文件 | 说明 |
|---|---|
| `summary.csv` | 各算法最终指标的均值和标准差 |
| `summary.json` | 同上，JSON 格式 |
| `curves_mean_std.csv` | 逐 Epoch 均值和标准差 |
| `final_metrics_per_seed.csv` | 每个 seed 的最终指标 |
| `paired_differences.csv` | 同一种子下算法之间的测试准确率与泛化间隙差值 |
| `table5_1.tex` / `table5_2.tex` | 论文表格片段 |

## 9. 已知限制与如实说明

1. 实验二没有达到任务建议的 50 个 Epoch。实际使用 30 个 Epoch、3 个随机种子；实验三使用 10 个 Epoch、1 个随机种子。原因是本机只有 4 GB 显存的 RTX 3050 Laptop GPU，单个 30-Epoch run 约需 22 分钟，完整 3 seed × 3 算法需要约 3.5 小时。所有缩减都在论文第五章中说明。
2. CIFAR-10 实验使用固定的权重衰减系数 `lambda`，而第三、四章定理使用几何衰减调度 `lambda_k = lambda(1-nu)^k`。因此第五章的实验不能视为对第三章全部收敛定理的直接验证，只能作为算法机制和训练表现的数值补充。
3. 实验比较的是 Adam、Adam+L2 和 AdamW，不包含 SGD+Momentum；论文第六章原先把 SGD 列入后续工作，现按实际完成情况调整。
4. 结果只反映 CIFAR-10 和 ResNet-18 这一特定设定，不能外推为大模型或所有任务上的普遍规律。
5. 由于运行环境禁止 multiprocessing 命名管道，正式 run 使用单进程数据管线；不同机器上的运行时间会不同。
6. 实验三只有单次随机种子，因此其趋势只作探索性分析，不用于声称统计显著性。
