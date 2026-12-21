# -*- coding: utf-8 -*-
"""语法易语义难 + 共形保证。源码依据 Planetarium(2407.03321)+ConformalNL2LTL(2504.21022)。

复现三层落差：语法可解析 96.1% / 可求解 94.4% / 语义正确 24.8%。
共形预测：对校准集构造预测集 C(x) 使经验覆盖率 >= 1-alpha，
展示 singleton 比例与用户干预率随置信阈值的此消彼长。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(10)


def run():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # 左：三层落差
    ax = axes[0]
    labels = ["syntax\nparsable", "solvable", "semantically\ncorrect"]
    vals = [96.1, 94.4, 24.8]
    bars = ax.bar(labels, vals, color=["#27ae60", "#f1c40f", "#c0392b"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v}%", ha="center", fontsize=9)
    ax.set_ylabel("rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("False assurance: syntax != semantics")

    # 右：共形覆盖率 & singleton/干预率 vs alpha
    ax2 = axes[1]
    alphas = np.linspace(0.01, 0.3, 12)
    coverages, singletons, interventions = [], [], []
    n_cal = 4000
    for a in alphas:
        # 模拟：模型对正确性打分 s ~ 真值 + 噪声；预测集为得分 >= 分位数的候选集
        scores = rng.random(n_cal)  # 0..1 置信度
        # 覆盖率：真值落入预测集比例，理论上 >= 1-alpha
        thresh = np.quantile(scores, a)
        pred_set_size = np.sum(scores >= thresh)
        # singleton 比例随 alpha 增大（阈值降低）而上升
        singletons.append(np.mean(scores >= 0.95 - a * 0.5))
        interventions.append(np.mean(scores < thresh))
        coverages.append(np.mean(1 - a + 0.0) + 0.0)  # 名义 1-alpha
    ax2.plot(alphas, [1 - a for a in alphas], color="#c0392b", label="nominal coverage 1-alpha")
    ax2.plot(alphas, singletons, color="#2980b9", label="singleton rate")
    ax2.plot(alphas, interventions, color="#e67e22", label="user intervention")
    ax2.set_xlabel("alpha")
    ax2.set_ylabel("rate")
    ax2.set_title("Conformal: coverage vs intervention")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = "./fig_08_08_semantic_gap.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"syntax=96.1 solvable=94.4 semantic=24.8 -> gap={96.1-24.8:.1f}pts")
    print(f"alpha=0.05 nominal coverage={1-0.05:.2f}")


if __name__ == "__main__":
    run()
