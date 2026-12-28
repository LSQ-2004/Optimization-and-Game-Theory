# AdamW 优化算法的原理、收敛性分析与实验研究

本工程是《优化与博弈》课程论文的 LaTeX 源文件。论文包含摘要、第一章至第六章；第五章报告在二维二次函数和 CIFAR-10 上实际完成的仿真实验，第六章据此调整了总结与后续工作。工程使用 XeLaTeX 编译，参考文献采用 GB/T 7714—2015 顺序编码制。

## 目录结构

```text
AdamW_Paper/
├── main.tex                 % 主文件：封面、前置部分、章节输入、参考文献
├── main.pdf                 % 已编译的论文 PDF
├── references.bib           % 参考文献数据库
├── README.md                % 本说明
├── chapters/
│   ├── abstract.tex         % 摘要与关键词
│   ├── chapter1.tex         % 引言
│   ├── chapter2.tex         % AdamW 算法原理
│   ├── chapter3.tex         % 收敛性分析
│   ├── chapter4.tex         % 收敛性结果的证明
│   ├── chapter5.tex         % 仿真实验与结果分析
│   └── chapter6.tex         % 结论
└── figures/
    ├── fig5_1_trajectories.pdf
    ├── fig5_2_objectives.pdf
    ├── fig5_3_param_norm.pdf
    ├── fig5_4_train_loss.pdf
    ├── fig5_5_test_acc.pdf
    ├── fig5_6_test_loss.pdf
    ├── fig5_7_train_test_acc.pdf
    ├── fig5_8_wd_test_acc.pdf
    ├── fig5_9_wd_gap.pdf
    ├── table5_1.tex
    └── table5_2.tex
```

实验代码、原始 CSV/JSON 和训练 checkpoint 位于同级的 `../experiments/` 目录，说明见 `../experiments/README.md`；完成情况、环境、结果位置和遗留问题见 `../experiments/EXPERIMENT_REPORT.md`。

## 编译方法

> 说明：项目内的 `.vscode/settings.json` 暂时将 LaTeX Workshop 的自动编译设为 `never`，避免编辑器自动编译与命令行编译同时写 `main.pdf`。如需恢复自动编译，可将 `latex-workshop.latex.autoBuild.run` 改为 `onSave` 或 `onFileChange`。

### 推荐方式

在工程根目录执行：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

`latexmk` 会自动完成 XeLaTeX、BibTeX 和必要的重复编译。

### 手动方式

若本机没有 `latexmk`，可按以下顺序执行：

```bash
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

至少需要两次 XeLaTeX 才能让交叉引用和文献引用稳定；若使用了 `natbib`，建议再执行一次 XeLaTeX。

## 环境要求

- TeX Live 2024 或更高版本（本工程在 TeX Live 2026 下测试通过）。
- 使用 XeLaTeX 编译。
- 需要 `ctex`、`amsmath`、`amssymb`、`booktabs`、`algorithm`、`algpseudocode`、`natbib`、`gbt7714`、`hyperref`、`cleveref`、`fancyhdr`、`titlesec` 等宏包。
- 主文件使用 `fontset=windows`，依赖 Windows 自带的宋体、黑体等中文字体。若在 Linux 或 macOS 上编译，可将主文件中的 `fontset=windows` 改为本机可用的中文配置，例如安装 Fandol 字体后使用 `fontset=fandol`，或改用 `fontset=mac` 并确保字体存在。

## 章节与编号说明

- 摘要、目录使用罗马数字页码，正文从第一章开始使用阿拉伯数字页码。
- 公式、表格、算法和定理按章编号。
- 第五章包含图 5-1 至图 5-9、表 5-1 和表 5-2；表 5-1 是 CIFAR-10 三种算法的最终结果，表 5-2 是权重衰减敏感性结果。
- 图 5-1 至图 5-3 由 `experiment1_quadratic` 生成，图 5-4 至图 5-7 由 `experiment2_cifar10` 生成，图 5-8 和图 5-9 由 `experiment3_weight_decay` 生成。

## 参考文献说明

`references.bib` 中的条目均已核对作者、题名、发表年份和主要出版信息。Zhou 等（2024）的定理编号以 IEEE TPAMI 正式版本为准；正文中明确区分了原文定理、本文的归纳性说明以及附加条件。第五章使用的 CIFAR-10、ResNet、Adam、AdamW 和自适应优化器泛化讨论均沿用已有文献编号。

## 当前版本的已知边界

1. 第五章实验没有使用任务建议的 50 或 100 个 Epoch：CIFAR-10 主实验使用 30 个 Epoch、3 个随机种子，权重衰减敏感性实验使用 10 个 Epoch、1 个随机种子。缩减原因和影响在第五章及 `../experiments/README.md` 中说明。
2. 实验使用固定的权重衰减系数，而第三、四章定理使用几何衰减调度 $\lambda_k=\lambda(1-\nu)^k$。第五章的实验是机制和训练表现层面的数值补充，不是对全部收敛定理的直接验证。
3. 理论部分只覆盖 Zhou 等（2024）所分析的非凸与 PL 设定，不涵盖所有 AdamW 变体或任意权重衰减调度。
4. 定理中的 $O(\epsilon^{-4})$ 与 $O(\epsilon^{-4}\log(1/\epsilon))$ 是在忽略常数因子后的表述；完整条件见第三章。
5. 封面中的姓名、学号、专业和指导教师为待填项，未编造作者信息。
