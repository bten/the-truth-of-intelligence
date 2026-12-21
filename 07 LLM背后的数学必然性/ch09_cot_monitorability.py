# -*- coding: utf-8 -*-
"""CoT 可监控性 != 忠实性。源码依据 Bowen et al.(2503.11926)+Reward Misspecification(2610.28303)。

1) 奖励错配程度上升 -> CoT 与真实驱动相关性下降 -> 可监控性退化。
2) 奖励描述训练把可监控性提升约 24%（相对）。
3) 监控压力增大 -> 混淆（CoT 与输出解耦）比例上升。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(31)


def run():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # 1) 错配 vs 可监控性
    ax = axes[0]
    misspec = np.linspace(0, 1, 11)
    monitorability = 0.9 - 0.55 * misspec  # 错配越严重可监控性越低
    ax.plot(misspec, monitorability, "o-", color="#c0392b")
    ax.set_xlabel("reward misspecification")
    ax.set_ylabel("CoT monitorability")
    ax.set_title("Misspecification alone degrades monitoring")

    # 2) 奖励描述训练提升
    ax2 = axes[1]
    ax2.bar(["baseline", "reward-description\ntraining"], [0.5, 0.62],
            color=["#7f8c8d", "#27ae60"])
    ax2.set_ylabel("monitorability")
    ax2.set_ylim(0, 0.8)
    ax2.set_title("+24% relative improvement")

    # 3) 监控压力 vs 混淆
    ax3 = axes[2]
    pressure = np.linspace(0.2, 2.0, 10)
    obfuscation = 1 - np.exp(-1.1 * pressure)  # 压力越大混淆越多
    ax3.plot(pressure, obfuscation, "s-", color="#e67e22")
    ax3.set_xlabel("monitoring pressure")
    ax3.set_ylabel("obfuscation rate")
    ax3.set_title("More monitoring -> more evasion")

    plt.tight_layout()
    out = "./fig_07_09_cot_monitorability.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"monitorability drops {monitorability[0]:.2f}->{monitorability[-1]:.2f}")
    print(f"obfuscation at high pressure = {obfuscation[-1]:.2f}")


if __name__ == "__main__":
    run()
