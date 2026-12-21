# -*- coding: utf-8 -*-
"""跨模型陪审团：用独立性换验证信号。源码依据 LLMs as a Jury (arXiv:2607.10139)。

闭式定律（论文 MAE 0.03）：给定 J 个独立模型各自正确率 p，
多数票正确率近似
  P_J = sum_{k>J/2} C(J,k) p^k (1-p)^{J-k}
跨模型误差相关性低于同源自洽；但 shared-error floor 给出天花板。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import comb


def condorcet(p, J):
    return sum(comb(J, k) * p ** k * (1 - p) ** (J - k) for k in range(J // 2 + 1, J + 1))


def run():
    rng = np.random.default_rng(1)
    J_list = [1, 3, 5, 7]
    p_single = 0.72  # 单模型正确率

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # 左图：闭式预测 vs Monte-Carlo 模拟，跨模型(低相关) vs 同源(高相关)
    ax = axes[0]
    preds = [condorcet(p_single, J) for J in J_list]
    ax.plot(J_list, preds, "o-", color="#c0392b", label="closed-form (Condorcet)")

    sim_cross = []
    sim_same = []
    n = 100000
    from statistics import NormalDist

    thr = NormalDist().inv_cdf(p_single)
    for J in J_list:
        # 跨模型：近独立 rho=0.05
        for rho, bucket in [(0.05, sim_cross), (0.85, sim_same)]:
            z0 = rng.standard_normal(n)
            zi = rng.standard_normal((n, J))
            s = np.sqrt(rho) * z0[:, None] + np.sqrt(1 - rho) * zi
            votes = (s <= thr).astype(int)
            acc = (votes.sum(axis=1) > J / 2).mean()
            bucket.append(acc)
    ax.plot(J_list, sim_cross, "s--", color="#2980b9", label="cross-model (rho=0.05)")
    ax.plot(J_list, sim_same, "^--", color="#7f8c8d", label="self-consistency (rho=0.85)")
    ax.set_xlabel("jury size J")
    ax.set_ylabel("consensus accuracy")
    ax.set_title("Cross-model jury vs self-consistency")
    ax.legend(fontsize=8)

    mae = np.mean(np.abs(np.array(sim_cross) - np.array(preds)))
    print(f"closed-form vs cross-model MAE = {mae:.4f}")

    # 右图：shared-error floor —— 随共享错误率上升，J 增大也无收益
    ax2 = axes[1]
    shared_err = np.linspace(0.0, 0.25, 12)  # 所有模型共同错误的先验概率
    Jfix = 7
    ceiling = 1 - shared_err  # 天花板
    ax2.plot(shared_err, ceiling, color="#c0392b", lw=2, label="shared-error floor")
    # 有限 J 的共识准确率略低于天花板
    achieved = np.array([condorcet(1 - e, Jfix) * (1 - e) + e * 0.0 for e in shared_err])
    ax2.plot(shared_err, achieved, "o--", color="#2980b9", label=f"jury J={Jfix}")
    ax2.set_xlabel("shared-error rate")
    ax2.set_ylabel("accuracy")
    ax2.set_title("Ceiling from shared priors")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = "./fig_08_04_llm_jury.png"
    plt.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    run()
