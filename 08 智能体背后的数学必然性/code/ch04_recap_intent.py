# -*- coding: utf-8 -*-
"""RECAP 意图重写：把话语->期望目标做成可评测的一段。
源码依据 RECAP (arXiv:2509.04472)。

四类挑战：欠指定 / 噪声 / 意图漂移 / 多意图。
模拟：未重写直接规划的 DAG 错误率 vs 显式重写后的错误率，
DPO 重写器在约 77.8% 情形等效或更优。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)

CHALLENGES = ["underspecified", "noisy", "drift", "multi-intent"]
BASE_ERR = [0.55, 0.48, 0.62, 0.58]  # 不重写的下游 DAG 错误率
REWRITE_GAIN = [0.34, 0.29, 0.40, 0.36]  # 重写带来的错误率下降


def run():
    n = 5000
    raw_err, rewritten_err = [], []
    for base, gain in zip(BASE_ERR, REWRITE_GAIN):
        raw = rng.random(n) < base
        rewritten = rng.random(n) < (base - gain)
        raw_err.append(raw.mean())
        rewritten_err.append(rewritten.mean())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    x = np.arange(len(CHALLENGES))
    ax.bar(x - 0.18, raw_err, 0.36, color="#7f8c8d", label="no rewrite")
    ax.bar(x + 0.18, rewritten_err, 0.36, color="#c0392b", label="explicit rewrite")
    ax.set_xticks(x)
    ax.set_xticklabels(CHALLENGES, rotation=15, fontsize=8)
    ax.set_ylabel("downstream DAG error rate")
    ax.set_title("Intent rewrite improves DAG quality")
    ax.legend(fontsize=8)

    # DPO 重写器等效或更优的比例
    ax2 = axes[1]
    labels = ["DPO\nrewriter", "baseline\nrewriter", "no\nrewrite"]
    equiv_or_better = [0.778, 0.61, 0.0]
    ax2.bar(labels, equiv_or_better, color=["#c0392b", "#e67e22", "#95a5a6"])
    ax2.set_ylabel("fraction equivalent or better")
    ax2.set_title("DPO rewriter: 77.8% equiv-or-better")
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    out = "./fig_08_04_recap_intent.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    for c, r, w in zip(CHALLENGES, raw_err, rewritten_err):
        print(f"{c:14s} raw={r:.3f} rewritten={w:.3f}")


if __name__ == "__main__":
    run()
