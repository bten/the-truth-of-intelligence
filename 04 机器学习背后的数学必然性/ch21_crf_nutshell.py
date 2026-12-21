# -*- coding: utf-8 -*-
"""CRF 是指数族：从逐帧 softmax 到整条序列的联合归一化。

逐帧 softmax:  p(a_1..a_n|Q) = prod_t softmax(h_t)[a_t]        （一元、独立）
线性链 CRF:    p(a_1..a_n|Q) = exp(sum_t h_t(a_t) + sum_t g(a_t,a_{t+1})) / Z
本脚本枚举全部 k^n 条路径，核对归一化、总相关（互信息）、
以及 (1/beta) logsumexp(beta * score) -> max score 的 max-plus 极限。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import product

np.random.seed(7)

k, n = 3, 6
h = np.random.randn(n, k)          # 一元打分
g = 0.8 * np.random.randn(k, k)    # 转移打分

paths = np.array(list(product(range(k), repeat=n)))
scores = h[np.arange(n), paths].sum(axis=1)
for t in range(n - 1):
    scores = scores + g[paths[:, t], paths[:, t + 1]]


def logsumexp(a):
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m)))


logZ = logsumexp(scores)
Z = np.exp(logZ)
p = np.exp(scores - logZ)

# 逐帧 softmax（一元模型）：每个位置独立归一化，整条序列的概率是乘积
q = np.exp(h) / np.exp(h).sum(axis=1, keepdims=True)
p_ind = np.exp(sum(np.log(q[t, paths[:, t]]) for t in range(n)))

# 两种模型的 argmax 路径
ind_path = q.argmax(axis=1)
ind_score = h[np.arange(n), ind_path].sum() + sum(g[ind_path[t], ind_path[t + 1]] for t in range(n - 1))
map_idx = int(scores.argmax())
map_path = paths[map_idx]
map_score = scores[map_idx]
n_diff = int(np.sum(ind_path != map_path))

# 熵与总相关：TC = sum_t H(y_t) - H(y_1..y_n)
H_joint = -np.sum(p * np.log(p))
marg = np.zeros((n, k))
for t in range(n):
    marg[t] = np.array([p[paths[:, t] == a].sum() for a in range(k)])
H_t = -np.sum(marg * np.log(marg), axis=1)
TC_crf = H_t.sum() - H_joint

marg_ind = np.zeros((n, k))
for t in range(n):
    marg_ind[t] = np.array([p_ind[paths[:, t] == a].sum() for a in range(k)])
H_t_ind = -np.sum(marg_ind * np.log(marg_ind), axis=1)
TC_ind = H_t_ind.sum() - (-np.sum(p_ind * np.log(p_ind)))

# Viterbi：max-plus 递推，与暴力最优路径对照
delta = h[0].copy()
for t in range(1, n):
    delta = np.max(delta[:, None] + g, axis=0) + h[t]
viterbi_score = delta.max()

# 温度极限：(1/beta) log sum exp(beta * s) -> max s
betas = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0])
softmax_vals = np.array([logsumexp(betas_i * scores) / betas_i for betas_i in betas])
gap_to_max = softmax_vals - map_score

fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))

top = np.argsort(-p)[:12]
axes[0].bar(np.arange(12) - 0.2, p[top], width=0.4, label="linear-chain CRF")
axes[0].bar(np.arange(12) + 0.2, p_ind[top], width=0.4, label="per-label softmax")
axes[0].set_xlabel("path rank"); axes[0].set_ylabel("probability")
axes[0].set_title("joint mass over top paths"); axes[0].legend(fontsize=8)

axes[1].semilogy(betas, gap_to_max, "o-")
axes[1].set_xscale("log", base=2)
axes[1].set_xlabel(r"inverse temperature $\beta$")
axes[1].set_ylabel(r"$\frac{1}{\beta}\log\sum e^{\beta s}-\max s$")
axes[1].set_title("log-sum-exp to max-plus")

idx = np.arange(n)
axes[2].bar(idx - 0.2, H_t, width=0.4, label="CRF marginals")
axes[2].bar(idx + 0.2, H_t_ind, width=0.4, label="per-label")
axes[2].set_xlabel("position"); axes[2].set_ylabel("entropy (nats)")
axes[2].set_title("per-position entropy"); axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_04_21_crf_nutshell.png", dpi=150, bbox_inches="tight")
plt.close()

print("k = %d, n = %d, paths = %d" % (k, n, k ** n))
print("Z = %.12f, log Z = %.12f" % (Z, logZ))
print("sum of all path probabilities = %.15f" % p.sum())
print("max score = %.12f, per-label argmax score = %.12f, gap = %.12f"
      % (map_score, ind_score, map_score - ind_score))
print("positions where per-label argmax != MAP: %d / %d" % (n_diff, n))
print("Viterbi score = %.12f, brute max = %.12f, diff = %.3e"
      % (viterbi_score, map_score, abs(viterbi_score - map_score)))
print("total correlation: CRF = %.12f, per-label = %.3e (should be 0)"
      % (TC_crf, TC_ind))
print("temperature: %s" % ", ".join("beta=%g gap=%.3e" % (b, gp) for b, gp in zip(betas, gap_to_max)))
print("max path prob: CRF = %.6f, per-label = %.6f" % (p.max(), p_ind.max()))
