# -*- coding: utf-8 -*-
"""AAF 可计算问责 + Reasonable Agent Standard。源码依据 AAF(2512.18561)+RAS(2606.00518)。

1) 消融：patch 是主要安全增益，detector-only/shaping-only 接近 PPO 基线。
2) kernel-SHAP 分布式归因：合谋者 Shapley 值显著高于普通成员。
3) 90% 运行阻止合谋，集体奖励 +12-18%，Gini 下降最多 33%。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(22)


def shapley_from_coalitions(n_agents, colluder_ids, n_samples=2000):
    """简化 kernel-SHAP：枚举随机联盟，按边际贡献估计合谋者的 Shapley 值。"""
    contrib = np.zeros(n_agents)
    for _ in range(n_samples):
        perm = rng.permutation(n_agents)
        coalition = set()
        for a in perm:
            # 价值函数：联盟中合谋者越多、伤害越大
            v_before = sum(1 for c in colluder_ids if c in coalition) * 1.0
            coalition.add(a)
            v_after = sum(1 for c in colluder_ids if c in coalition) * 1.0
            contrib[a] += v_after - v_before
    return contrib / n_samples


def run():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # 1) 消融
    ax = axes[0]
    strategies = ["PPO\nbaseline", "detector\nonly", "shaping\nonly", "full\nAAF(patch)"]
    safety = [0.12, 0.16, 0.19, 0.93]
    ax.bar(strategies, safety, color=["#95a5a6", "#95a5a6", "#95a5a6", "#c0392b"])
    ax.set_ylabel("collusion prevented rate")
    ax.set_title("Ablation: patch is the gain")

    # 2) Shapley 归因
    ax2 = axes[1]
    colluder_ids = {1, 4}
    shap = shapley_from_coalitions(8, colluder_ids)
    colors = ["#c0392b" if i in colluder_ids else "#7f8c8d" for i in range(8)]
    ax2.bar(range(8), shap, color=colors)
    ax2.set_xlabel("agent id")
    ax2.set_ylabel("kernel-SHAP attribution")
    ax2.set_title("Distributed responsibility")

    # 3) 奖励与 Gini
    ax3 = axes[2]
    metrics = ["collusion\nprevented", "collective\nreward +", "Gini\nreduction"]
    vals = [90, 15, 33]
    ax3.bar(metrics, vals, color=["#c0392b", "#27ae60", "#2980b9"])
    ax3.set_ylabel("percent")
    ax3.set_title("AAF outcomes (simulation)")

    plt.tight_layout()
    out = "./fig_08_10_accountability_aaf.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"colluder Shapley = {shap[1]:.3f},{shap[4]:.3f} vs normal ~{shap[0]:.3f}")
    print("full AAF safety=0.93 vs baseline=0.12")


if __name__ == "__main__":
    run()
