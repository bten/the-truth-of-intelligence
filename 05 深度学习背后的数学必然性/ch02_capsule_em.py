# -*- coding: utf-8 -*-
"""
第 4 章 4.10 前沿进展：矩阵 Capsule 与 EM 路由——用高斯混合做路由

矩阵胶囊用一个 2x2 姿态矩阵 M 描述特征（旋转 + 尺度），展平后是 4 维向量。
EM 路由把上层胶囊看作下层姿态向量的高斯混合分量：
    E 步：R_ij = pi_j N(x_i; mu_j, sigma_j^2) / sum_j ...
    M 步：mu_j, sigma_j^2, pi_j 用 R_ij 加权更新
协方差取对角阵。每轮 EM 都使对数似然不减，因此路由必然单调收敛；
方差越小、成员越多，胶囊的激活值越高。

输出：fig_05_02_capsule_em.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(23)


# ----------------------------------------------------------------------
# 1. 三类矩阵胶囊：姿态 = 尺度 x 旋转，加小噪声
# ----------------------------------------------------------------------
def pose(scale, deg, noise=0.035):
    a = np.deg2rad(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return scale * R + noise * np.random.randn(2, 2)


specs = [(1.00, 10.0), (0.65, 75.0), (0.35, 145.0)]
poses, labels = [], []
for j, (s, deg) in enumerate(specs):
    for _ in range(12):
        poses.append(pose(s, deg))
        labels.append(j)
poses = np.array(poses)                 # 36 x 2 x 2
X = poses.reshape(len(poses), -1)       # 36 x 4，姿态矩阵展平
labels = np.array(labels)
n, d = X.shape
k = 3


def log_gauss(X, mu, var):
    return -0.5 * np.sum(np.log(2 * np.pi * var) + (X - mu) ** 2 / var, axis=1)


def softmax_rows(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


# 初始化：三个数据点作均值，全局方差作初值
idx = np.random.choice(n, k, replace=False)
mu = X[idx].copy()
var = np.tile(X.var(axis=0) + 0.05, (k, 1))
pi = np.full(k, 1.0 / k)
EPS = 1e-4

ll_hist = []
for it in range(25):
    # E 步
    logp = np.stack([np.log(pi[j] + 1e-12) + log_gauss(X, mu[j], var[j])
                     for j in range(k)], axis=1)
    ll = float(np.sum(np.log(np.exp(logp).sum(axis=1) + 1e-300)))
    R = softmax_rows(logp)
    ll_hist.append(ll)
    # M 步
    Nk = R.sum(axis=0) + 1e-12
    pi = Nk / n
    mu = (R.T @ X) / Nk[:, None]
    var = np.stack([(R[:, j:j + 1] * (X - mu[j]) ** 2).sum(axis=0) / Nk[j]
                    for j in range(k)])
    var = np.maximum(var, EPS)

ll_hist = np.array(ll_hist)
diffs = np.diff(ll_hist)

print("=== 小型 EM 路由（36 个 2x2 姿态矩阵 -> 3 个高斯胶囊，25 轮）===")
print(f"对数似然：iter1 = {ll_hist[0]:.4f}, iter2 = {ll_hist[1]:.4f}, "
      f"iter5 = {ll_hist[4]:.4f}, iter10 = {ll_hist[9]:.4f}, iter25 = {ll_hist[-1]:.4f}")
print(f"单调性：最小增量 dLL = {diffs.min():.6f}，是否单调不减 = {bool((diffs >= -1e-9).all())}")
print("收敛后的姿态矩阵（均值）：")
for j in range(k):
    M = mu[j].reshape(2, 2)
    print(f"  胶囊 {j}: [[{M[0, 0]: .3f}, {M[0, 1]: .3f}], [{M[1, 0]: .3f}, {M[1, 1]: .3f}]]")

mean_std = np.mean(np.sqrt(var), axis=1)
beta_u, beta_a, lam = 0.0, 0.0, 0.02
cost = (beta_u + np.sum(np.log(np.sqrt(var)), axis=1)) * R.sum(axis=0)
act = 1.0 / (1.0 + np.exp(-lam * (beta_a - cost)))
print(f"各胶囊平均标准差 sigma_j = {np.round(mean_std, 3)}")
print(f"各胶囊激活值 a_j (lambda=0.02) = {np.round(act, 3)}")
print(f"最终责任度熵均值 = {float(-np.sum(R * np.log(R + 1e-12), axis=1).mean()):.4f}")
print(f"硬分配与真实类别的聚类纯度 = "
      f"{max(float(np.mean(np.argmax(R, axis=1) == np.array(p)[labels])) for p in __import__('itertools').permutations(range(k))) * 100:.1f}%")


# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

ax = axes[0]
assign = np.argmax(R, axis=1)
conf = R.max(axis=1)
for j in range(k):
    m = assign == j
    ax.scatter(X[m, 0], X[m, 1], s=60, alpha=0.35 + 0.65 * conf[m])
    ax.scatter(mu[j, 0], mu[j, 1], marker='*', s=380, c='gold', edgecolor='k',
               zorder=5)
ax.set_xlabel(r'pose entry $M_{00}$')
ax.set_ylabel(r'pose entry $M_{01}$')
ax.set_title('EM routing on 2x2 pose matrices')
ax.grid(True, ls=':', alpha=0.4)

ax = axes[1]
ax.plot(np.arange(1, len(ll_hist) + 1), ll_hist, 'o-', color='crimson', lw=2,
        markersize=3.5)
ax.set_xlabel('EM iteration')
ax.set_ylabel('log-likelihood')
ax.set_title(f'Log-likelihood increases every step (min $\\Delta$={diffs.min():.2f})')
ax.grid(True, ls=':', alpha=0.5)

ax = axes[2]
xs = np.arange(k)
ax.bar(xs - 0.18, mean_std, width=0.36, color='steelblue', label=r'mean $\sigma_j$')
ax.set_ylabel(r'mean std $\bar{\sigma}_j$')
ax.set_xticks(xs)
ax.set_xticklabels([f'capsule {j}' for j in range(k)])
ax2 = ax.twinx()
ax2.plot(xs, act, 'D-', color='darkorange', lw=2, label=r'activation $a_j$')
ax2.set_ylabel(r'activation $a_j$')
ax2.set_ylim(0, 1.05)
ax.set_title('Small variance + more members -> high activation')
lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc='lower right')

fig.tight_layout()
fig.savefig('fig_05_02_capsule_em.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_capsule_em.png")
