# -*- coding: utf-8 -*-
"""
ch08_contrastive_grad_accum.py

对比学习能不能用梯度累积？（https://spaces.ac.cn/archives/8471）

普通梯度累积成立的前提是 loss 对样本可加。但 InfoNCE 的分母跨样本：

    L = -Σ_{i,j} t_ij log p_ij,   p_ij = e^{s_ij} / Σ_k e^{s_ik}

把它拆成两半时，分母里少了"另一半"的负样本：

    L_{2b}  ≠  L_b^(1) + L_b^(2)

所以直接累积小 batch 的梯度 ≠ 大 batch 的梯度。但可以做一次额外前向来修正：
利用 stop_gradient，

    ∇L = ∇ Σ_i ⟨ h_i , 2 Σ_j (p̄_ij - t_ij) h_j^sg ⟩ / n,
    p̄_ij = (p_ij + p_ji)/2

右边每个样本的梯度可加，于是可以正常做梯度累积。

本脚本用有限差分比较三种梯度与"真·大 batch 梯度"的余弦相似度：
  1) naive：分块计算各自 loss 再累积；
  2) corrected：先全量前向算出 h̃_i，再分块对 ⟨h_i, h̃_i⟩ 求梯度。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(2024)
d, n_items = 8, 16
n = 2 * n_items                     # 每个样本两个视图，配对放在相邻位置
tau = 0.10

X = rng.normal(0, 1, (n, d))
partner = np.array([i ^ 1 for i in range(n)])   # 相邻两行互为正样本
T = np.zeros((n, n))
T[np.arange(n), partner] = 1.0


def encode(W, X):
    Z = X @ W
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def logits(H):
    S = H @ H.T / tau
    np.fill_diagonal(S, -1e9)
    return S


def softmax_rows(S):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(axis=1, keepdims=True)


def loss_full(W):
    P = softmax_rows(logits(encode(W, X)))
    return -np.mean(np.log(P[np.arange(n), partner] + 1e-12))


def loss_chunk(W, idx):
    Xi = X[idx]
    ti = np.array([np.where(idx == partner[i])[0][0] for i in idx])
    P = softmax_rows(logits(encode(W, Xi)))
    return -np.mean(np.log(P[np.arange(len(idx)), ti] + 1e-12))


def fd_grad(fun, W, eps=1e-6):
    g = np.zeros_like(W)
    for k in range(W.size):
        Wp, Wm = W.copy(), W.copy()
        Wp.flat[k] += eps
        Wm.flat[k] -= eps
        g.flat[k] = (fun(Wp) - fun(Wm)) / (2 * eps)
    return g


def naive_accum_grad(W, chunk):
    blocks = [np.arange(s, s + chunk) for s in range(0, n, chunk)]
    g = np.zeros_like(W)
    for idx in blocks:
        g += fd_grad(lambda Wm, idx=idx: loss_chunk(Wm, idx), W)
    return g / len(blocks)


def corrected_grad(W, chunk):
    """先全量前向得到 h̃（stop_gradient），再分块累积 ⟨h_i, h̃_i⟩ 的梯度。"""
    H0 = encode(W, X)
    P = softmax_rows(logits(H0))
    Pbar = 0.5 * (P + P.T)                  # p̄_ij = (p_ij + p_ji)/2
    H_tilde = 2.0 / tau * (Pbar - T) @ H0    # 与 θ 无关的"标签"向量（温度已并入）
    g = np.zeros_like(W)
    n_blocks = n // chunk
    for s in range(0, n, chunk):
        idx = np.arange(s, s + chunk)
        f = lambda Wm, idx=idx: np.mean(np.sum(encode(Wm, X)[idx] * H_tilde[idx], axis=1))
        g += fd_grad(f, W)
    return g / n_blocks


W0 = np.eye(d) * 0.7 + rng.normal(0, 0.05, (d, d))
g_true = fd_grad(loss_full, W0)

def cosine(a, b):
    return float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b)))


chunks = [4, 8, 16, 32]   # 子 batch 至少要有若干负样本，b=2 时 loss 恒为 log2、梯度为 0
cos_naive, cos_corr = [], []
for c in chunks:
    gn = naive_accum_grad(W0, c)
    gc = corrected_grad(W0, c)
    cos_naive.append(cosine(gn, g_true))
    cos_corr.append(cosine(gc, g_true))

rel_naive4 = np.linalg.norm(naive_accum_grad(W0, 4) - g_true) / np.linalg.norm(g_true)
rel_corr4 = np.linalg.norm(corrected_grad(W0, 4) - g_true) / np.linalg.norm(g_true)

# 损失本身也不可加：两个半 batch 的 loss 之和 ≠ 全 batch loss
half = n // 2
L_half_sum = loss_chunk(W0, np.arange(0, half)) + loss_chunk(W0, np.arange(half, n))
L_full = loss_full(W0)

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

ax = axes[0]
bars = ax.bar(['naive 梯度累积\n(chunk=4)', '修正后累积\n(chunk=4)'],
              [cos_naive[0], cos_corr[0]], color=['crimson', 'seagreen'],
              width=0.5, edgecolor='k')
for b, v in zip(bars, [cos_naive[0], cos_corr[0]]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, '%.4f' % v,
            ha='center', fontsize=12)
ax.axhline(1.0, color='k', ls='--', lw=1.4)
ax.set_ylim(min(cos_naive[0], cos_corr[0]) - 0.05, 1.03)
ax.set_ylabel('与全量梯度方向的余弦相似度', fontsize=11)
ax.set_title('直接累积漏掉另一半负样本；修正后与全量梯度一致', fontsize=12)
ax.grid(True, axis='y', alpha=0.25)

ax = axes[1]
ax.plot(chunks, cos_naive, 'o-', color='crimson', lw=2.3, ms=7, label='naive 梯度累积')
ax.plot(chunks, cos_corr, 's-', color='seagreen', lw=2.3, ms=7, label='修正后梯度累积')
ax.set_xscale('log', base=2)
ax.set_xlabel('子 batch 视图数 $b$（总视图数 $n=32$，对数轴）', fontsize=11)
ax.set_ylabel('与全量梯度的余弦相似度', fontsize=11)
ax.set_title('子 batch 越大越接近全量，但只有修正版恒等于全量梯度', fontsize=12)
ax.grid(True, which='both', alpha=0.25)
ax.legend(fontsize=10, loc='lower right')

plt.tight_layout()
plt.savefig('fig_05_08_06.png', dpi=150)

print('L(全量) 与两半 loss 之和    : %.4f vs %.4f' % (L_full, L_half_sum))
print('naive 累积 (chunk=4) 余弦   : %.4f，相对误差 %.1f%%'
      % (cos_naive[0], rel_naive4 * 100))
print('修正累积 (chunk=4) 余弦     : %.6f，相对误差 %.1e'
      % (cos_corr[0], rel_corr4))
print('chunk=32（即不分块）余弦    : naive %.4f / 修正 %.6f'
      % (cos_naive[-1], cos_corr[-1]))
