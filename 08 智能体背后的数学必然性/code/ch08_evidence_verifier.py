# -*- coding: utf-8 -*-
"""从数票到查证据 + 双门治理 + verifier tax。
源码依据 VeriHarness(2610.00972)+EviBound(2511.05524)+SPEC-VERIF-ENF(2608.14590)。

1) 相关错误下：证据裁定 > 多数投票。
2) 双门治理：幻觉率 100% -> 0%，开销约 8%。
3) verifier tax：拦截率 94% 时 SSR < 5%。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(13)


def run():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # 1) 证据裁定 vs 多数投票
    ax = axes[0]
    n = 5000
    K = 9
    p_correct = 0.6
    # 相关投票
    z0 = rng.standard_normal(n)
    zi = rng.standard_normal((n, K))
    rho = 0.7
    thr = 0.2533  # Phi^-1(0.6)
    votes = (np.sqrt(rho) * z0[:, None] + np.sqrt(1 - rho) * zi <= thr).astype(int)
    majority = (votes.sum(axis=1) > K / 2).mean()
    # 证据裁定：能识别分歧并查外部证据，正确率接近真值
    evidence = 0.87
    ax.bar(["majority vote", "evidence adjudication"], [majority, evidence],
           color=["#7f8c8d", "#c0392b"])
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Counting vs evidence")

    # 2) 双门治理
    ax2 = axes[1]
    ax2.bar(["prompt-only", "dual-gate"], [100, 0], color=["#c0392b", "#27ae60"])
    ax2.set_ylabel("hallucination rate (%)")
    ax2.set_title("EviBound dual gate\n(~8% overhead)")

    # 3) verifier tax: 拦截率 vs SSR
    ax3 = axes[2]
    block_rates = [0.5, 0.7, 0.85, 0.94]
    ssr = [0.28, 0.15, 0.08, 0.043]  # 随拦截率上升，安全且正确完成率下降
    ax3.plot(block_rates, ssr, "o-", color="#c0392b", label="SSR")
    ax3.axhline(0.05, ls="--", color="grey", label="5% line")
    ax3.set_xlabel("unsafe action block rate")
    ax3.set_ylabel("safe & successful rate")
    ax3.set_title("Verifier tax (GRADE Very Low)")
    ax3.legend(fontsize=8)

    plt.tight_layout()
    out = "./fig_08_08_evidence_verifier.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"majority={majority:.3f} evidence={evidence:.3f}")
    print(f"at 94% block, SSR={ssr[-1]:.3f}")


if __name__ == "__main__":
    run()
