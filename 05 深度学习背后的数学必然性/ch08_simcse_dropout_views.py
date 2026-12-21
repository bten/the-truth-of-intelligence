# -*- coding: utf-8 -*-
"""
ch08_simcse_dropout_views.py

SimCSE：把 Dropout 当作数据扩增（https://spaces.ac.cn/archives/8348）

对同一个句子做两次带 Dropout 的前向，得到两个略有差异的向量
h_i^(0), h_i^(1)，把它们当作正样本对，batch 内其他句子当作负样本：

    L = -Σ_i Σ_{α=0,1} log  exp(cos(h_i^(α), h_i^(1-α))/τ)
                             -----------------------------------------------
                             Σ_{j≠i} exp(cos(h_i^(α), h_j^(α))/τ)
                             + Σ_j exp(cos(h_i^(α), h_j^(1-α))/τ)

本脚本在一个可控的"语义簇"数据上训练一个线性编码器，
扫描 Dropout 比例 p，观察两视图余弦相似度与 kNN 检索纯度如何变化，
复现"p 太小正样本无差异、p 太大正样本被破坏"的折中。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(7)


def make_semantic_data(n_class=40, per_class=8, dim=32, noise=1.15, centers=None, seed=0):
    """每个类一个随机语义中心，句子 = 中心 + 噪声；训练/测试共用同一批中心。"""
    local = np.random.default_rng(seed)
    if centers is None:
        centers = local.normal(size=(n_class, dim))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    X, y = [], []
    for c in range(n_class):
        for _ in range(per_class):
            X.append(centers[c] + noise * local.normal(size=dim) / np.sqrt(dim))
            y.append(c)
    return np.array(X), np.array(y), centers


X_tr, y_tr, centers = make_semantic_data(seed=11)
X_te, y_te, _ = make_semantic_data(centers=centers, seed=22)


def dropout(x, p, rng):
    if p <= 0:
        return x
    mask = (rng.random(x.shape) > p).astype(np.float64) / (1.0 - p)
    return x * mask


def encode(X, W):
    H = X @ W
    n = np.linalg.norm(H, axis=1, keepdims=True) + 1e-12
    return H / n, n


def simcse_loss_and_grad(X, W, p, tau, rng):
    """两次 Dropout 前向 + InfoNCE，返回 loss 与对 W 的梯度。"""
    B = X.shape[0]
    X0, X1 = dropout(X, p, rng), dropout(X, p, rng)
    H0, n0 = encode(X0, W)
    H1, n1 = encode(X1, W)
    Z = np.vstack([H0, H1])                     # (2B, d)
    S = Z @ Z.T / tau
    np.fill_diagonal(S, -1e9)                   # 排除自身
    S -= S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    target = np.concatenate([np.arange(B, 2 * B), np.arange(0, B)])
    loss = -np.mean(np.log(P[np.arange(2 * B), target] + 1e-12))

    # 反向传播：dL/dS = (P - onehot) / (2B)
    G = P.copy()
    G[np.arange(2 * B), target] -= 1.0
    G /= (2 * B)
    G /= tau
    # S = Z Z^T  =>  dL/dZ = (G + G^T) Z
    dZ = (G + G.T) @ Z
    # Z = H / ||H||，反传需乘上 1/||H||
    dH = np.zeros_like(dZ)
    for k, (Hk, nk) in enumerate([(H0, n0), (H1, n1)]):
        dZk = dZ[k * B:(k + 1) * B]
        dH[k * B:(k + 1) * B] = (dZk - Hk * np.sum(dZk * Hk, axis=1, keepdims=True)) / nk
    dW = X0.T @ dH[:B] + X1.T @ dH[B:]
    return loss, dW


def train_simcse(X, p, tau=0.05, steps=260, lr=0.05, seed=0):
    local = np.random.default_rng(seed)
    d = X.shape[1]
    W = np.eye(d) * 0.5 + local.normal(0, 0.02, (d, d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        loss, gW = simcse_loss_and_grad(X, W, p, tau, local)
        m = b1 * m + (1 - b1) * gW
        v = b2 * v + (1 - b2) * gW ** 2
        W -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    return W


def knn_purity(X_tr, y_tr, X_te, y_te, W):
    Htr, _ = encode(X_tr, W)
    Hte, _ = encode(X_te, W)
    sim = Hte @ Htr.T
    pred = y_tr[np.argmax(sim, axis=1)]
    return np.mean(pred == y_te)


def view_cosine(X, W, p, n_pairs=400, seed=0):
    local = np.random.default_rng(seed)
    idx = local.integers(0, len(X), n_pairs)
    c = []
    for i in idx:
        a, _ = encode(dropout(X[i:i + 1], p, local), W)
        b, _ = encode(dropout(X[i:i + 1], p, local), W)
        c.append(float((a @ b.T).item()))
    return np.mean(c)


ps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
purity, cos_sim = [], []
for p in ps:
    W = train_simcse(X_tr, p, seed=1)
    purity.append(knn_purity(X_tr, y_tr, X_te, y_te, W))
    cos_sim.append(view_cosine(X_te, W, p))

purity = np.array(purity)
best_p = ps[int(np.argmax(purity))]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
ax = axes[0]
ax.plot(ps, purity * 100, 'o-', color='royalblue', lw=2.4, ms=8, label='kNN 检索纯度（代理 STS 指标）')
ax.axvline(0.3, color='gray', ls='--', lw=1.5, label='中文实验常用 Dropout=0.3')
ax.annotate('最优 p=%.1f，纯度 %.1f%%' % (best_p, purity.max() * 100),
            xy=(best_p, purity.max() * 100), xytext=(best_p + 0.05, purity.max() * 100 + 3.0),
            arrowprops=dict(arrowstyle='->', color='navy'), fontsize=10, color='navy')
ax.set_ylim(purity.min() * 100 - 6, purity.max() * 100 + 9)
ax.set_xlabel('Dropout 比例 $p$', fontsize=11)
ax.set_ylabel('检索纯度 (%)', fontsize=11)
ax.set_title('两次 Dropout 视角下：p 太小则正样本无差异', fontsize=12)
ax.grid(True, alpha=0.25)
ax.legend(fontsize=9, loc='lower right')

ax = axes[1]
ax.plot(ps, cos_sim, 's-', color='darkorange', lw=2.4, ms=8, label='两视图平均余弦相似度')
ax.set_xlabel('Dropout 比例 $p$', fontsize=11)
ax.set_ylabel('$\\cos(h^{(0)}, h^{(1)})$', fontsize=11)
ax.set_title('p 越大，两次前向的"正样本"差异越大', fontsize=12)
ax.set_ylim(0, 1.02)
ax.grid(True, alpha=0.25)
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig('fig_05_08_03.png', dpi=150)

print('扫描的 Dropout 比例      :', ps)
print('kNN 检索纯度 (%)         :', ', '.join('%.1f' % (v * 100) for v in purity))
print('最优 p                   : %.1f' % best_p)
print('p=0.1 / 0.3 的两视图余弦 : %.3f / %.3f' % (cos_sim[1], cos_sim[3]))
