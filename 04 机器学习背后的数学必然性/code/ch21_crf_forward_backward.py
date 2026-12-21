# -*- coding: utf-8 -*-
"""线性链 CRF 的前向-后向：对数配分函数就是一个矩阵乘积的对数。

    Z(x) = 1^T diag(H_1) G diag(H_2) ... G diag(H_n) 1
    alpha_t = (alpha_{t-1} G) * H_t,   beta_t = G (beta_{t+1} * H_{t+1})
    p(y_t=a|x) = alpha_t(a) beta_t(a) / Z
本脚本用 k^n 条路径的暴力枚举验证 Z、边缘概率与梯度，并说明
朴素指数在分数放大时溢出、必须在对数域做前向-后向。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import product

np.random.seed(5)

k = 3
n = 6
h = np.random.randn(n, k)              # 发射分数
g = np.random.randn(k, k)              # 转移分数
G = np.exp(g)
H = np.exp(h)


def logsumexp(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def forward_backward(h, g):
    H = np.exp(h)
    G = np.exp(g)
    alpha = np.zeros((n, k))
    alpha[0] = H[0]
    for t in range(1, n):
        alpha[t] = (alpha[t - 1] @ G) * H[t]
    beta = np.zeros((n, k))
    beta[-1] = 1.0
    for t in range(n - 2, -1, -1):
        beta[t] = G @ (beta[t + 1] * H[t + 1])
    Z = np.sum(alpha[-1])
    marg = alpha * beta / Z
    pair = np.zeros((n - 1, k, k))
    for t in range(n - 1):
        pair[t] = (alpha[t][:, None] * G * H[t + 1][None, :] * beta[t + 1][None, :]) / Z
    return Z, marg, pair, alpha, beta


Z, marg, pair, alpha, beta = forward_backward(h, g)

# 暴力枚举所有路径
paths = np.array(list(product(range(k), repeat=n)))
scores = h[np.arange(n), paths].sum(axis=1)
for t in range(n - 1):
    scores = scores + g[paths[:, t], paths[:, t + 1]]
w = np.exp(scores - scores.max())
Z_brute = np.exp(scores.max()) * w.sum()
marg_brute = np.zeros((n, k))
for t in range(n):
    for a in range(k):
        marg_brute[t, a] = w[paths[:, t] == a].sum() / w.sum()
pair_brute = np.zeros((n - 1, k, k))
for t in range(n - 1):
    for a in range(k):
        for b in range(k):
            pair_brute[t, a, b] = w[(paths[:, t] == a) & (paths[:, t + 1] == b)].sum() / w.sum()

# 梯度：dlogZ/dh = 边缘，dlogZ/dg = 相邻边缘
def logZ_of(params):
    hh = params[:n * k].reshape(n, k)
    gg = params[n * k:].reshape(k, k)
    H = np.exp(hh); G = np.exp(gg)
    a = H[0].copy()
    for t in range(1, n):
        a = (a @ G) * H[t]
    return np.log(a.sum())

params = np.concatenate([h.ravel(), g.ravel()])
eps = 1e-6
grad_num = np.zeros_like(params)
for i in range(len(params)):
    pp = params.copy(); pp[i] += eps
    pm = params.copy(); pm[i] -= eps
    grad_num[i] = (logZ_of(pp) - logZ_of(pm)) / (2 * eps)
grad_ana = np.concatenate([marg.ravel(), pair.sum(axis=0).ravel()])
grad_err = np.max(np.abs(grad_num - grad_ana))

# 对数域前向：分数放大 40 倍后朴素指数溢出
h2, g2 = 200 * h, 200 * g
with np.errstate(over="ignore"):
    a = np.exp(h2[0])
    for t in range(1, n):
        a = (a @ np.exp(g2)) * np.exp(h2[t])
    naive_Z = a.sum()

la = h2[0].copy()
for t in range(1, n):
    la = logsumexp(la[:, None] + g2, axis=0) + h2[t]
logZ_scaled = logsumexp(la, axis=0)
path_scores2 = h2[np.arange(n), paths].sum(axis=1)
for t in range(n - 1):
    path_scores2 = path_scores2 + g2[paths[:, t], paths[:, t + 1]]
logZ_brute2 = logsumexp(path_scores2, axis=0)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
im0 = axes[0].imshow(marg, aspect="auto", cmap="viridis")
axes[0].set_xlabel("label"); axes[0].set_ylabel("position")
axes[0].set_title("marginals p(y_t=a|x)")
plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

idx = np.arange(k)
axes[1].bar(idx - 0.2, pair[2].sum(axis=1), width=0.4, label="forward-backward")
axes[1].bar(idx + 0.2, pair_brute[2].sum(axis=1), width=0.4, label="brute force")
axes[1].set_title("pair marginal at t=2")
axes[1].set_xlabel("label a"); axes[1].legend(fontsize=8)

ns = np.arange(1, 11)
axes[2].semilogy(ns, k ** ns, "o-", label=r"$k^n$ paths")
axes[2].semilogy(ns, ns * k * k, "s-", label=r"$n k^2$ forward-backward")
axes[2].set_xlabel("length n"); axes[2].set_ylabel("operations")
axes[2].set_title("exponential vs linear")
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_04_21_crf_forward_backward.png", dpi=150, bbox_inches="tight")
plt.close()

print("k =", k, " n =", n, " paths =", k ** n)
print("Z = %.12f, brute = %.12f, rel err = %.3e" % (Z, Z_brute, abs(Z - Z_brute) / Z_brute))
print("marginal max abs err = %.3e" % np.max(np.abs(marg - marg_brute)))
print("pair marginal max abs err = %.3e" % np.max(np.abs(pair - pair_brute)))
print("gradient max abs err = %.3e" % grad_err)
print("sum over labels of marginal =", np.round(marg.sum(axis=1), 12))
print("scaled: naive Z = %s, logZ forward = %.6f, logZ brute = %.6f, diff = %.3e"
      % (str(naive_Z), logZ_scaled, logZ_brute2, abs(logZ_scaled - logZ_brute2)))
print("complexity: k^n =", k ** n, " n*k^2 =", n * k * k, " ratio = %.3f" % (k ** n / (n * k * k)))
