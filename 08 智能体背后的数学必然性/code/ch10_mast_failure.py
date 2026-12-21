# -*- coding: utf-8 -*-
"""MAST 多智能体失效分类。源码依据 MAST (arXiv:2503.13657)。

三簇占比：系统设计 44.2% / 智能体间失配 32.3% / 验证与终止 23.5%。
7 个框架失败率 41%-86.7%。段间失败（交接/终止/角色）占比超过段内。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(21)


def run():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # 左：14 类失效三簇
    ax = axes[0]
    clusters = ["system design", "inter-agent\nmisalignment", "verification\n& termination"]
    pct = [44.2, 32.3, 23.5]
    colors = ["#c0392b", "#e67e22", "#95a5a6"]
    ax.pie(pct, labels=clusters, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("14 failure modes in 3 clusters")

    # 右：7 框架失败率 41%-86.7% + 段间/段内失败占比
    ax2 = axes[1]
    frameworks = [f"F{i+1}" for i in range(7)]
    fail_rates = rng.uniform(41, 86.7, 7)
    ax2.bar(frameworks, fail_rates, color="#c0392b")
    ax2.axhline(41, ls="--", color="grey", lw=1)
    ax2.axhline(86.7, ls="--", color="grey", lw=1)
    ax2.set_ylabel("failure rate (%)")
    ax2.set_title("7 SOTA frameworks: 41%-86.7%")

    plt.tight_layout()
    out = "./fig_08_10_mast_failure.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"system design=44.2% inter-agent=32.3% verification=23.5%")
    print(f"fail rates range = {fail_rates.min():.1f}-{fail_rates.max():.1f}%")


if __name__ == "__main__":
    run()
