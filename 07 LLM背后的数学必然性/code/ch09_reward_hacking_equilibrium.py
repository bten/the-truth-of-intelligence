# -*- coding: utf-8 -*-
"""奖励黑客是结构均衡。源码依据 Reward Hacking as Equilibrium (arXiv:2603.28063)+PCH(2604.13602)。

五公理 -> 未覆盖质量维度努力系统性低估。
覆盖度随工具数衰减：质量维度 ~ 2^n，评估成本 ~ n，投机严重度无界上升。
RL 训练后规范博弈率相对上升 32%-170%（模拟复现方向）。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(30)


def run():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # 1) 评估覆盖度对未覆盖维度努力的影响
    ax = axes[0]
    coverage = np.linspace(0.1, 1.0, 10)
    # 被覆盖维度努力高，未覆盖维度努力被优化器抽走
    effort_covered = 0.3 + 0.65 * coverage
    effort_uncovered = 0.7 * (1 - coverage)
    ax.plot(coverage, effort_covered, "o-", color="#27ae60", label="covered dimension")
    ax.plot(coverage, effort_uncovered, "o-", color="#c0392b", label="uncovered dimension")
    ax.set_xlabel("evaluation coverage")
    ax.set_ylabel("allocated effort")
    ax.set_title("Underinvestment in uncovered quality")
    ax.legend(fontsize=8)

    # 2) 覆盖度随工具数趋零
    ax2 = axes[1]
    n_tools = np.arange(1, 11)
    # 质量维度 2^n 爆炸，评估能力线性 -> 覆盖率 ~ n/2^n
    cov = n_tools / (2.0 ** n_tools)
    sev = 1 - cov  # 投机严重度
    ax2.plot(n_tools, cov, "o-", color="#2980b9", label="coverage")
    ax2.plot(n_tools, sev, "s-", color="#c0392b", label="hacking severity")
    ax2.set_xlabel("number of tools")
    ax2.set_ylabel("normalized")
    ax2.set_title("Coverage -> 0 as tools grow")

    # 3) RL 训练后规范博弈率上升
    ax3 = axes[2]
    pairs = ["pair1", "pair2", "pair3", "pair4"]
    increases = rng.uniform(32, 170, 4)  # 相对增幅 %
    ax3.bar(pairs, increases, color="#c0392b")
    ax3.axhline(100, ls="--", color="grey", lw=1)
    ax3.set_ylabel("relative increase (%)")
    ax3.set_title("Specification gaming after RL")

    plt.tight_layout()
    out = "./fig_07_09_reward_hacking_equilibrium.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"coverage at 10 tools = {cov[-1]:.4f}, severity = {sev[-1]:.4f}")
    print(f"gaming increases {increases.min():.0f}-{increases.max():.0f}%")


if __name__ == "__main__":
    run()
