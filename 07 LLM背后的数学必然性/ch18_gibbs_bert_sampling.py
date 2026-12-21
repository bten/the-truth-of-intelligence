# -*- coding: utf-8 -*-
"""
BERT 也能"说话"：MLM + Gibbs 采样为什么能采样句子
参考：苏剑林《【搜出来的文本】⋅（三）基于BERT的文本采样》
      https://spaces.ac.cn/archives/8119

Gibbs 采样每次只重采一个位置，条件分布 p(y|x_-i) 正好是 MLM 的输出。
脚本在一个可精确计算的二值马尔可夫随机场（MRF）上验证：
  1) 单点 Gibbs 核满足细致平衡，因此平稳分布就是 p(x)；
  2) 经验边缘分布收敛到精确边缘分布；
  3) 想覆盖全部位置需要约 l·H_l 次单点更新（优惠券收集）；
  4) 状态空间是固定长度序列的集合，Gibbs 不会改变长度。
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

l = 20                      # 序列长度
b, J = 0.2, 0.6             # 偏置与相邻耦合（p ∝ exp(sum b s_i + J s_i s_{i+1})）


def energy(s):
    return -(b * s.sum() + J * (s[:-1] * s[1:]).sum())


def prob(seqs):
    e = np.array([energy(s) for s in seqs])
    e = -e                                    # 权重 = exp(-E)
    e -= e.max()
    w = np.exp(e)
    return w / w.sum()


# ---------------- 精确边缘分布（转移矩阵 DP） ----------------
def exact_marginals(l_, b_, J_):
    """用 2x2 转移矩阵逐位递推，得到 p(s_i=1) 与 p(s_i=1,s_{i+1}=1)"""
    # 权重的因式分解：exp(b s_1) * prod_i exp(b s_{i+1} + J s_i s_{i+1})
    T = np.array([[1.0, np.exp(b_)],
                  [1.0, np.exp(b_ + J_)]])
    alphas = [np.array([1.0, np.exp(b_)])]
    for _ in range(l_ - 1):
        alphas.append(alphas[-1] @ T)
    alphas = np.array(alphas)                          # (l, 2)
    betas = [np.ones(2)]
    for _ in range(l_ - 1):
        betas.append(T @ betas[-1])
    betas = np.array(betas[::-1])                      # (l, 2)
    Z = alphas[0] @ betas[0]
    m1 = np.array([alphas[i][1] * betas[i][1] / Z for i in range(l_)])
    m2 = np.array([alphas[i][1] * T[1, 1] * betas[i + 1][1] / Z for i in range(l_ - 1)])
    return m1, m2


m1_exact, m2_exact = exact_marginals(l, b, J)

# ---------------- Gibbs 采样 ----------------
def gibbs(steps, x0=None, seed=0):
    r = np.random.default_rng(seed)
    x = [int(v) for v in (r.random(l) < 0.5)] if x0 is None else list(x0)
    counts = [0.0] * l
    pair_counts = [0.0] * (l - 1)
    e = math.exp
    for _ in range(steps):
        i = int(r.random() * l)
        nb = 0.0
        if i > 0:
            nb += J * x[i - 1]
        if i < l - 1:
            nb += J * x[i + 1]
        p1 = 1.0 / (1.0 + e(-(b + nb)))          # p(s_i=1 | rest)
        x[i] = 1 if r.random() < p1 else 0
        for j in range(l):
            counts[j] += x[j]
        for j in range(l - 1):
            pair_counts[j] += x[j] * x[j + 1]
    return (np.array(counts) / steps, np.array(pair_counts) / steps)


steps = 300000
m1_emp, m2_emp = gibbs(steps)

print("=== 单点 Gibbs 的收敛性（l=%d，%d 次单点更新）===" % (l, steps))
print("边缘概率的最大绝对误差 = %.4f" % np.abs(m1_emp - m1_exact).max())
print("相邻对 p(s_i=1,s_{i+1}=1) 的最大绝对误差 = %.4f" % np.abs(m2_emp - m2_exact).max())
print("经验均值 1 的比例 = %.4f，精确值 = %.4f"
      % (m1_emp.mean(), m1_exact.mean()))

# ---------------- 精确验证细致平衡：小系统 l=4 ----------------
l4 = 4
states = np.array([[int(c) for c in format(k, "0%db" % l4)] for k in range(2 ** l4)])
pi = prob(states)
idx = {tuple(s): k for k, s in enumerate(states)}
K = np.zeros((len(states), len(states)))
for k, s in enumerate(states):
    for i in range(l4):
        nb = 0.0
        if i > 0:
            nb += J * s[i - 1]
        if i < l4 - 1:
            nb += J * s[i + 1]
        p1 = 1.0 / (1.0 + np.exp(-(b + nb)))
        for val, pv in ((1, p1), (0, 1 - p1)):
            t = s.copy()
            t[i] = val
            K[k, idx[tuple(t)]] += pv / l4
print("\n=== l=%d 时 Gibbs 核的细致平衡检查 ===" % l4)
print("max |pi K - pi| = %.2e" % np.abs(pi @ K - pi).max())
db = max(abs(pi[a] * K[a, c] - pi[c] * K[c, a]) for a in range(len(states)) for c in range(len(states)))
print("max |pi_a K_ab - pi_b K_ba| = %.2e" % db)

# ---------------- 混合速度：覆盖所有位置所需步数 ----------------
H = sum(1.0 / k for k in range(1, l + 1))
print("\n=== 混合速度 ===")
print("覆盖全部 %d 个位置所需期望单点更新数 l·H_l = %.1f（= %.1f 轮）"
      % (l, l * H, H))

TVs = []
sweeps = [1, 2, 4, 8, 16, 32, 64]
for sw in sweeps:
    m1_e, _ = gibbs(l * sw * 20, seed=1)
    TVs.append(np.abs(m1_e - m1_exact).max())
print("最大边缘误差随轮数变化：", ", ".join("%d:%.3f" % (s, t) for s, t in zip(sweeps, TVs)))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

axes[0].plot(np.arange(l), m1_exact, "o-", label="exact p(s_i=1)")
axes[0].plot(np.arange(l), m1_emp, "s--", label="Gibbs estimate")
axes[0].set_xlabel("position i")
axes[0].set_ylabel("marginal probability")
axes[0].set_title("Single-site Gibbs reproduces exact marginals")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].semilogy(sweeps, TVs, "o-", color="#c63")
axes[1].axvline(H, color="gray", ls=":", label=r"$lH_l/l = H_l$ sweeps")
axes[1].set_xlabel("number of sweeps")
axes[1].set_ylabel("max marginal error")
axes[1].set_title("Mixing scales with the coupon-collector time")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_18_gibbs_bert_sampling.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_18_gibbs_bert_sampling.png")
