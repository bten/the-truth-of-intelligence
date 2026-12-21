# -*- coding: utf-8 -*-
"""SPEC-VERIF-ENF 五目标不可兼得 + GRADE 证据画像。
源码依据 Toward Safe LLM Agents Survey (arXiv:2608.14590)。

1) 六方法族 x 五目标雷达图：无一覆盖全部五维。
2) GRADE：九项主张七项 Very Low、零 High。
3) verifier tax: 94% 拦截对应 SSR < 5%。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _cnfont import setup_cn_font
setup_cn_font()

GOALS = ["soundness", "completeness", "scalability", "grounding", "utility"]
# 六方法族在五目标上的得分（示意，按综述定性判断）
METHODS = {
    "NL->formal": [0.6, 0.4, 0.5, 0.8, 0.6],
    "static verify": [0.95, 0.3, 0.4, 0.3, 0.5],
    "runtime enforce": [0.85, 0.35, 0.8, 0.5, 0.6],
    "probabilistic": [0.5, 0.4, 0.7, 0.4, 0.7],
    "provenance audit": [0.4, 0.3, 0.6, 0.6, 0.7],
    "alignment": [0.2, 0.5, 0.9, 0.4, 0.8],
}


def run():
    fig = plt.figure(figsize=(14, 4.6))

    # 左：雷达
    ax = plt.subplot(1, 3, 1, projection="polar")
    angles = np.linspace(0, 2 * np.pi, len(GOALS), endpoint=False).tolist()
    angles += angles[:1]
    for name, scores in METHODS.items():
        s = scores + scores[:1]
        ax.plot(angles, s, linewidth=1.5, label=name)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(GOALS, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_title("No method covers all 5 goals", fontsize=10)
    ax.legend(loc="upper right", fontsize=6)

    # 中：GRADE 分布
    ax2 = plt.subplot(1, 3, 2)
    grades = ["High", "Moderate", "Low", "Very Low"]
    counts = [0, 0, 2, 7]
    bars = ax2.bar(grades, counts, color=["#27ae60", "#f1c40f", "#e67e22", "#c0392b"])
    for b, c in zip(bars, counts):
        ax2.text(b.get_x() + b.get_width() / 2, c + 0.1, str(c), ha="center")
    ax2.set_ylabel("number of claims")
    ax2.set_title("GRADE: 7/9 Very Low")

    # 右：verifier tax
    ax3 = plt.subplot(1, 3, 3)
    ax3.bar(["block rate", "SSR"], [94, 4.3], color=["#c0392b", "#e67e22"])
    ax3.axhline(5, ls="--", color="grey", lw=1)
    ax3.set_ylabel("percent")
    ax3.set_title("Verifier tax (94% vs <5%)")

    plt.tight_layout()
    out = "./fig_08_10_spec_verif_enf.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print("GRADE: 7 Very Low, 0 High; no method covers all 5 goals")


if __name__ == "__main__":
    run()
