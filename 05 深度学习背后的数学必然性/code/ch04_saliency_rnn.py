# -*- coding: utf-8 -*-
"""
第 4 章 4.11 前沿进展：RNN 模型中输入的重要性——Saliency 的连乘分解

模型：二维隐藏状态的 tanh RNN
    h_t = tanh(W_h h_{t-1} + W_x e_t + b),  h_0 = 0
其中 e_t 是第 t 个词的二维嵌入，h_n 是送入分类器的最终状态。

Saliency（苏剑林，https://spaces.ac.cn/archives/4582）：
    d_t = ||h_n - h_t|| / ||h_n||
    s_t = d_{t-1} - d_t
        = (||h_n-h_{t-1}|| - ||h_n-h_t||) / ||h_n||

本脚本核验：
  1. 望远镜恒等式 sum_t s_t = d_0 - d_n = 1（h_0=0 时）；
  2. 雅可比连乘 dh_n/dh_{t-1} = prod_j diag(1-h_j^2) W_h，
     与有限差分逐列核对；
  3. 一阶展开 s_t ≈ (h_n-h_{t-1})·(h_t-h_{t-1}) / (||h_n|| ||h_n-h_{t-1}||)，
     即 saliency 是每一步位移在“指向目标”方向上的投影。

运行：python ch04_saliency_rnn.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# 二维词嵌入：pos 表示强情感词，neu 表示中性词
E = {
    'neu': np.array([0.35, 0.20]),
    'pos': np.array([1.00, -0.10]),
}
words = ['neu', 'pos', 'pos', 'neu', 'neu', 'neu']
emb = np.array([E[w] for w in words])
n = len(words)

# RNN 参数（固定，保证可复现）
W_h = np.array([[1.15, 0.30],
                [-0.35, 1.05]])
W_x = 0.3 * np.array([[1.00, 0.20],
                      [0.25, 0.90]])
b = 0.3 * np.array([0.05, -0.05])


def step(h_prev, e):
    return np.tanh(W_h @ h_prev + W_x @ e + b)


# 前向
H = np.zeros((n + 1, 2))          # H[0] = h_0 = 0
for t in range(1, n + 1):
    H[t] = step(H[t - 1], emb[t - 1])

h_n = H[n]
norm_hn = np.linalg.norm(h_n)
d = np.linalg.norm(h_n - H, axis=1) / norm_hn      # d[0..n]
s = d[:-1] - d[1:]                                  # s[t-1] 对应第 t 个词

# 一阶投影公式
s_proj = np.zeros(n)
for t in range(1, n + 1):
    r_prev = h_n - H[t - 1]
    delta = H[t] - H[t - 1]
    s_proj[t - 1] = (r_prev @ delta) / (norm_hn * np.linalg.norm(r_prev))

# 解析雅可比连乘 J_prod[t-1] = dh_n/dh_{t-1}
J = np.eye(2)
J_prod = [None] * (n + 1)
for t in range(n, 0, -1):
    D = np.diag(1.0 - H[t] ** 2)
    J = J @ (D @ W_h)
    J_prod[t - 1] = J.copy()

# 有限差分 Jacobian
def h_n_from(h_start, start):
    h = h_start.copy()
    for j in range(start, n + 1):
        h = step(h, emb[j - 1])
    return h


def fd_jacobian(t):
    Jn = np.zeros((2, 2))
    base = H[t - 1]
    eps = 1e-6
    for k in range(2):
        e = np.zeros(2)
        e[k] = eps
        Jn[:, k] = (h_n_from(base + e, t) - h_n_from(base - e, t)) / (2 * eps)
    return Jn


errs = []
for t in range(1, n + 1):
    errs.append(np.abs(J_prod[t - 1] - fd_jacobian(t)).max()
                / np.abs(J_prod[t - 1]).max())

print("=== RNN saliency 数值核验 ===")
print("序列:", words)
print("最终状态 h_n =", np.array2string(h_n, precision=6))
print("归一化距离 d_t =", np.array2string(d, precision=6))
print("saliency s_t   =", np.array2string(s, precision=6))
print(f"望远镜和 sum(s) = {s.sum():.15f}  (应为 1)")
print(f"最大偏差 |sum(s)-1| = {abs(s.sum()-1.0):.3e}")

print("\n一阶投影 s_proj =", np.array2string(s_proj, precision=6))
rel = np.abs(s - s_proj) / np.maximum(np.abs(s), 1e-12)
print(f"投影公式最大相对误差 = {rel.max():.2%}，平均 = {rel.mean():.2%}")

print("\n解析 vs 有限差分 Jacobian 的最大相对误差 = %.3e" % max(errs))
print("雅可比连乘 ||dh_n/dh_{t-1}||:",
      ", ".join(f"t={t}:{np.linalg.norm(J_prod[t-1]):.4f}" for t in range(1, n + 1)))

print("\n相邻重复词 pos 的 saliency: s2=%.6f, s3=%.6f（后出现者更小）"
      % (s[1], s[2]))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

ax = axes[0]
ax.plot(H[:, 0], H[:, 1], '-o', color='tab:blue', ms=4, lw=1.4,
        label=r'$h_0\to h_n$')
ax.scatter([h_n[0]], [h_n[1]], s=110, marker='*', color='crimson', zorder=5,
           label=r'target $h_n$')
for t in range(n + 1):
    ax.annotate(f'h{t}', (H[t, 0], H[t, 1]), textcoords='offset points',
                xytext=(5, 5), fontsize=8)
ax.set_xlabel(r'$h^{(1)}$')
ax.set_ylabel(r'$h^{(2)}$')
ax.set_title('(a) Hidden-state trajectory')
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

ax = axes[1]
colors = ['tab:gray' if w == 'neu' else 'tab:orange' for w in words]
ax.bar(np.arange(1, n + 1), s, color=colors, edgecolor='k', linewidth=0.6)
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(np.arange(1, n + 1))
ax.set_xticklabels([f'{i}\n{w}' for i, w in zip(range(1, n + 1), words)])
ax.set_xlabel('position / word type')
ax.set_ylabel(r'$s_t$')
ax.set_title(r'Per-word saliency (telescoping sum $=1$)')
ax.grid(alpha=0.3, axis='y')

fig.tight_layout()
out = os.path.join(HERE, 'fig_05_04_saliency_rnn.png')
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"\n图片已保存: {out}")
