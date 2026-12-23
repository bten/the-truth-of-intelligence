# 智能的真相：AI 背后的数学必然性

**The Truth of Intelligence: The Mathematical Inevitability Behind AI**

> 一套九卷本中文数理丛书：从拓扑、测度、最优化与统计力学出发，逐层拆解统计学、因果推理、运筹学、机器学习、深度学习、强化学习、大语言模型与通用智能体背后的数学结构。

本仓库为**公开阅读版**，收录全书 Markdown 正文、插图与自包含 Python 示例代码。


---

## 📚 九卷导航

建议先读 [总序《00 序.md》](./00%20%E5%BA%8F.md)，再按 00 → 08 顺序阅读。每卷目录下的 `README.md` 为该卷分册索引与章节导读入口。

| 卷 | 书名 | 主题 | 章数 | 入口 |
|:--:|:--|:--|:--:|:--:|
| 00 | 《人类理智如何突破直觉的局限：从数据空间到真实世界》 | 拓扑连续、黎曼流形、巴拿赫/希尔伯特空间、再生核、高维集中、负曲率双曲流形 | 22 | [分册索引](./00%20%E4%BA%BA%E7%B1%BB%E7%90%86%E6%99%BA%E5%A6%82%E4%BD%95%E7%AA%81%E7%A0%B4%E7%9B%B4%E8%A7%89%E7%9A%84%E5%B1%80%E9%99%90/README.md) |
| 01 | 《统计学背后的数学必然性：从原理到实践》 | 数据压缩与统计量、似然与充分统计量、中心极限定理、推断与裁决、信念迭代、高维非参数、因果 | 27 | [分册索引](./01%20%E7%BB%9F%E8%AE%A1%E5%AD%A6%E8%83%8C%E5%90%8E%E7%9A%84%E6%95%B0%E5%AD%A6%E5%BF%85%E7%84%B6%E6%80%A7/README.md) |
| 02 | 《因果推理背后的数学必然性：从原理到实践》 | 潜在结果与选择偏倚、DAG 与 do 算子、准实验与合成控制、反事实溯因、因果 AI 表征 | 15 | [分册索引](./02%20%E5%9B%A0%E6%9E%9C%E6%8E%A8%E7%90%86%E8%83%8C%E5%90%8E%E7%9A%84%E6%95%B0%E5%AD%A6%E5%BF%85%E7%84%B6%E6%80%A7/README.md) |
| 03 | 《运筹学背后的数学必然性：从原理到实践》 | 凸多面体与单纯形、对偶与 KKT、内点中心路径、网络流与全模幺、组合优化与割平面、随机排队与算力调度 | 18 | [分册索引](./03%20%E8%BF%90%E7%AD%B9%E5%AD%A6%E8%83%8C%E5%90%8E%E7%9A%84%E6%95%B0%E5%AD%A6%E5%BF%85%E7%84%B6%E6%80%A7/README.md) |
| 04 | 《机器学习背后的数学必然性：从原理到实践》 | 学习问题、风险最小化、泛化、线性模型、概率模型、树集成、无监督与降维、神经网络、评估与可信实践 | 50 | [分册索引](./04%20%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E8%83%8C%E5%90%8E%E7%9A%84%E6%95%B0%E5%AD%A6%E5%BF%85%E7%84%B6%E6%80%A7/README.md) |
| 05 | 《深度学习背后的数学必然性：从原理到实践》 | 表达与容量、几何与对称、优化与动力学、稳定与泛化、自监督与表征学习 | 31 | [分册索引](./05%20%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E8%83%8C%E5%90%8E%E7%9A%84%E6%95%B0%E5%AD%A6%E5%BF%85%E7%84%B6%E6%80%A7/README.md) |
| 06 | 《强化学习背后的数学必然性：从原理到实践》 | MDP 与不动点、无模型估值、策略梯度、信任区域与最大熵、致命三要素与离线强化学习 | 19 | [分册索引](./06%20%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0%E8%83%8C%E5%90%8E%E7%9A%84%E6%95%B0%E5%AD%A6%E5%BF%85%E7%84%B6%E6%80%A7/README.md) |
| 07 | 《LLM背后的数学必然性：从原理到实践》 | 语言与分词、注意力、位置编码、网络结构、训练、规模律、对齐、推理与效率、多模态 | 44 | [分册索引](./07%20LLM%E8%83%8C%E5%90%8E%E7%9A%84%E6%95%B0%E5%AD%A6%E5%BF%85%E7%84%B6%E6%80%A7/README.md) |
| 08 | 《智能体背后的数学必然性：从原理到实践》 | 感知与世界模型、推理与规划（思维树）、记忆检索、工具行动与语法投影、多智能体博弈 | 15 | [分册索引](./08%20%E6%99%BA%E8%83%BD%E4%BD%93%E8%83%8C%E5%90%8E%E7%9A%84%E6%95%B0%E5%AD%A6%E5%BF%85%E7%84%B6%E6%80%A7/README.md) |

## 🧭 如何阅读

- **先读总序与分册索引**：总序给出全系的数学主线与九卷关系；每卷根目录的 `序章.md` 说明三个学习承诺，`README.md` 为「部分 → 主题章 → 节」的章节索引。
- **留意「结论的边界」**：正文每个核心定理/结论后附 `> **结论的边界**：…`，写明成立前提、结论强度与不覆盖的范围。
- **「必然性」的五层含义**：L1 严格定理｜L2 条件性结论｜L3 理论解释（含建模类比）｜L4 经验规律｜L5 启发式类比或开放猜想。00/01 卷为早期叙事体例，部分段落以「必然性」提示收束，条件限定写在该段文字内；正文凡与边界注记冲突之处，以边界注记为准。
- **前沿引文**：书中前沿小节标注了 arXiv 编号与作者，可自行检索原文核对。

## 📌 阅读定位与成熟度

- **定位**：本丛书是跨卷的综合、导读与索引——把分散在标准教材与原始论文中的结论放到统一视角下重新组织，并逐条标注条件与边界。它不替代标准教材与原始论文（如统计推断的 Casella & Berger、机器学习的 ESL / PRML / Murphy、强化学习的 Sutton & Barto），关键推导、数值与前沿论断请回原始文献核对。
- **成熟度不一**：总序为 V2.2；00、01 卷为早期叙事体例，条件写在段内（见总序「阅读说明」）；04、07 卷仍处于初稿阶段，前沿小节随新论文持续增补。各卷完成度不同，引用时请以各卷的边界注记为准。
- **前沿主题**：最新研究进展已按主题并入各正式主题章（编号 `部分.主题章.节`），并标注 arXiv 编号等来源以便回溯；它们属于文献追踪与评论性质（多为 L3–L5），不保证每条推导都已独立验算，关键结论请回原始论文核对。

## 💻 示例代码

- 各卷 `code/` 目录下的 `*.py` 为与正文配套的独立 Python 示例脚本，`figures/` 目录下的 `fig_*.png` 为书中插图（多由对应脚本生成）。
- 脚本**自包含、自造数据**，不依赖外部数据文件；按脚本需要安装 `numpy`、`matplotlib`、`scipy`、`scikit-learn`、`torch` 等第三方库。
- 建议在虚拟环境中进入 `code/` 目录运行：`python chXX_xxx.py`（脚本会在当前目录输出图片，不会改动 `figures/` 中的随书插图）。少数脚本运行时间较长。

## 📁 仓库结构

```text
.
├── 00 序.md                      # 总序
├── 00 人类理智如何突破直觉的局限/
│   ├── README.md                 # 分册索引
│   ├── 序章.md                   # 卷序章（独立单文件）
│   ├── 第一部分_<中文主题名>/     # 按主题分目录
│   │   ├── 1.1章 <中文主题名>.md
│   │   └── 1.2章 <中文主题名>.md
│   ├── figures/                  # 插图（fig_*.png）
│   └── code/                     # 示例代码（ch*.py）
├── 01 统计学背后的数学必然性/
├── …
└── 08 智能体背后的数学必然性/
```


授权条款见 [LICENSE](./LICENSE)（中英双语）。

## English

This repository hosts the public reading edition of the nine-volume Chinese series ***The Truth of Intelligence: The Mathematical Inevitability Behind AI*** (00–08): from topology, measure theory, optimization and statistical mechanics to statistics, causal inference, operations research, machine learning, deep learning, reinforcement learning, large language models and general AI agents. It contains the Markdown text, figures and self-contained Python examples. Each volume stores its figures in `figures/` and its example scripts in `code/`. The series is a cross-volume synthesis and reading guide, not a substitute for standard textbooks or primary papers: key derivations and frontier claims should be checked against the original sources. The volumes differ in maturity (the preface is V2.2; volumes 00–01 follow an earlier narrative style; volumes 04 and 07 are still early drafts), and frontier sections track recent arXiv papers and blog posts — read them together with the boundary notes.

License: see [LICENSE](./LICENSE).
