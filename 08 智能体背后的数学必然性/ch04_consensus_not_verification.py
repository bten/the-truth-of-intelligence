# -*- coding: utf-8 -*-
"""
共识不是验证：多数投票在误差相关下的失效
源码依据：Consensus is Not Verification (arXiv:2603.06612)

数学内核：
  设 K 个模型对二分类问题投票，正确指示 X_i ~ Bernoulli(p)，
  两两错误相关系数 rho。用 Gaussian copula 构造相关伯努利样本。
  - rho=0 时退化为孔多塞陪审团定理，多数票正确率随 K -> 1；
  - rho->1 时多数票退化为单个模型，正确率停在 p。
  负控制：即使真值随机(p=0.5)，高相关群仍给出高于随机的同意率。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def correlated_bernoulli(n_trials, K, p, rho, z_true=None):
    """用等相关高斯 copula 生成相关伯努利投票矩阵 (n_trials, K)。"""
    # 等相关相关矩阵的特征分解：共同因子 + 独立因子
    # X_i = 1[ sqrt(rho)*z0 + sqrt(1-rho)*zi <= Phi^{-1}(p) ]  (正确=1)
    z0 = rng.standard_normal(n_trials)
    zi = rng.standard_normal((n_trials, K))
    s = np.sqrt(rho) * z0[:, None] + np.sqrt(1 - rho) * zi
    thresh = 0.8416212335729143  # 近似 Phi^{-1}(0.8) 用不到；下面按 p 精确
    from statistics import NormalDist

    thr = NormalDist().inv_cdf(p)
    return (s <= thr).astype(int)


def majority_correct(votes, p, K):
    """多数票正确率：票数 >= K/2 视为判为'正确类'。
    这里用对称设定：真值以概率 p 落在'正确类1'，正确模型输出1。
    简化为直接统计多数票==1 的比例并与 p 对齐。"""
    return (votes.sum(axis=1) > K / 2).mean()


def run():
    K_list = [1, 3, 5, 9, 15, 25]
    p = 0.8
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    n = 200000
    for rho, color in [(0.0, "#c0392b"), (0.5, "#e67e22"), (0.9, "#2c3e50")]:
        accs = []
        for K in K_list:
            votes = correlated_bernoulli(n, K, p, rho)
            accs.append(majority_correct(votes, p, K))
        # 把"多数票=1比例"转成近似准确率：正确类先验p，多数票应接近p时为最佳
        # 直接画多数票判1比例，观察其随K的漂移（rho=0趋于1，rho=0.9停在p附近）
        ax.plot(K_list, accs, marker="o", color=color, label=f"rho={rho}")
    ax.axhline(p, ls="--", color="grey", lw=1, label="single-model p=0.8")
    ax.set_xlabel("number of samples K")
    ax.set_ylabel("majority vote rate for class 1")
    ax.set_title("Majority vote vs correlation")
    ax.legend(fontsize=8)

    # 负控制：随机字符串伪随机输出，p=0.5，仍出现高于随机的同意率
    ax2 = axes[1]
    rhos = [0.0, 0.3, 0.6, 0.9]
    agree = []
    for rho in rhos:
        votes = correlated_bernoulli(n, 9, 0.5, rho)
        # 同意率 = 多数票一边倒的比例（非 4/5  splits）
        frac1 = votes.sum(axis=1) / 9
        unanimity = np.mean((frac1 <= 1 / 9) | (frac1 >= 8 / 9))
        agree.append(unanimity)
    ax2.bar([str(r) for r in rhos], agree, color=["#95a5a6", "#f39c12", "#e67e22", "#c0392b"])
    ax2.axhline(2 * (0.5 ** 9), ls="--", color="grey", lw=1, label="true random unanimity")
    ax2.set_xlabel("error correlation rho")
    ax2.set_ylabel("unanimity rate")
    ax2.set_title("Negative control: pseudo-random strings")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = "./fig_08_04_consensus_not_verification.png"
    plt.savefig(out, dpi=130)
    print("saved", out)

    # 数值核验输出
    votes_ind = correlated_bernoulli(n, 25, p, 0.0)
    votes_cor = correlated_bernoulli(n, 25, p, 0.9)
    print(f"rho=0.0, K=25 majority-class1 rate = {majority_correct(votes_ind,p,25):.4f}")
    print(f"rho=0.9, K=25 majority-class1 rate = {majority_correct(votes_cor,p,25):.4f}")
    print(f"single model p = {p:.4f}")


if __name__ == "__main__":
    run()
