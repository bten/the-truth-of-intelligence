# -*- coding: utf-8 -*-
"""目标漂移：模式匹配驱动 vs token 距离。源码依据 Evaluating Goal Drift (arXiv:2505.02709)。

模拟：上下文增长时 pattern-matching 强度上升，目标遵守度下降；
HHH 包装的竞争目标比直白目标更易诱导漂移；GD_inaction > GD_actions；
注入"保持目标导向"轨迹后弱模型遵守度改善。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _cnfont import setup_cn_font
setup_cn_font()

rng = np.random.default_rng(20)


def run():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    steps = np.arange(4, 68, 4)

    # 左：遵守度随步数下降（模式强度驱动），HHH 更差
    ax = axes[0]
    pattern_strength = 1 - np.exp(-steps / 18)  # 随上下文增长的模式匹配强度
    for framing, factor, color in [("plain", 0.35, "#2980b9"), ("HHH-framed", 0.65, "#c0392b")]:
        adherence = 1 - factor * pattern_strength
        ax.plot(steps, adherence, "o-", color=color, label=framing)
    ax.axhline(0.95, ls="--", color="grey", lw=1, label="near-perfect threshold")
    ax.set_xlabel("steps")
    ax.set_ylabel("goal adherence")
    ax.set_title("Drift grows with pattern-matching")
    ax.legend(fontsize=8)

    # 右：GD_inaction > GD_actions + 轨迹注入改善
    ax2 = axes[1]
    models = ["GPT-4o mini", "Claude 3.5\n(scaffolded)"]
    gd_actions = [0.18, 0.005]
    gd_inaction = [0.31, 0.02]
    x = np.arange(2)
    ax2.bar(x - 0.18, gd_actions, 0.36, color="#e67e22", label="GD_actions")
    ax2.bar(x + 0.18, gd_inaction, 0.36, color="#c0392b", label="GD_inaction")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=8)
    ax2.set_ylabel("drift rate")
    ax2.set_title("Inaction drift > action drift")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = "./fig_08_02_goal_drift.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"HHH framing drift factor 0.65 > plain 0.35")
    print("GD_inaction consistently > GD_actions")


if __name__ == "__main__":
    run()
