# -*- coding: utf-8 -*-
"""
第 4 章 4.8 前沿进展：Capsule 是什么——把神经元换成向量，把池化换成路由

标量神经元只输出一个数，Capsule 输出一个向量（姿态 + 模长）。
动态路由把上层胶囊当作下层胶囊的聚类中心，用 "一致性" 反复修正耦合系数：
    c_ij = softmax_j(b_ij)
    s_j  = sum_i c_ij u_i
    v_j  = squash(s_j)
    b_ij = <u_i, v_j>
本脚本在二维玩具数据上迭代路由，展示聚类、耦合熵下降与姿态保留，
并与 "最大池化只留一个标量最大值" 作对照。

输出：fig_05_02_capsule_routing.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(7)


# ----------------------------------------------------------------------
# 1. 二维玩具胶囊：三类，每类 4 个向量，模长各异
# ----------------------------------------------------------------------
centers_true = np.array([[3.0, 0.8], [-2.4, 2.2], [0.6, -3.2]])
U, labels = [], []
for j, c in enumerate(centers_true):
    for _ in range(4):
        U.append(c + 0.55 * np.random.randn(2))
        labels.append(j)
U = np.array(U)
labels = np.array(labels)
n, d = U.shape
k = 3

# 每个输出胶囊 j 配一个共享变换矩阵 W_j（共享版 Capsule）：不同视角对应不同旋转，
# 再用极小的扰动打破 "均匀耦合" 的对称不动点。
angles = np.deg2rad([0.0, 65.0, 130.0])
W = np.array([[[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]] for a in angles])
W += 0.03 * np.random.randn(*W.shape)
U_hat = np.einsum('id,jde->ije', U, W)      # n x k x 2


def squash(s):
    norm = np.linalg.norm(s, axis=-1, keepdims=True)
    return norm ** 2 / (1.0 + norm ** 2) * s / (norm + 1e-12)


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def route(U_hat, k, iters=5):
    n = U_hat.shape[0]
    b = 0.15 * np.random.randn(n, k)        # 打破 b=0 时的均匀对称性
    history = []
    for _ in range(iters):
        c = softmax(b)
        s = np.einsum('ij,ijd->jd', c, U_hat)
        v = squash(s)
        history.append(v.copy())
        b = np.einsum('ijd,jd->ij', U_hat, v)
    return v, c, history


v_final, c_final, hist = route(U_hat, k, iters=8)
v0 = hist[0]

move = [np.linalg.norm(hist[t] - hist[t - 1], axis=1).max() for t in range(1, len(hist))]
ent = -np.sum(c_final * np.log(c_final + 1e-12), axis=1)
assign = np.argmax(c_final, axis=1)


def purity(assign, labels, k):
    """对胶囊编号的任意置换取最优，得到与类别顺序无关的聚类纯度。"""
    import itertools
    return max(float(np.mean(assign == np.array(p)[labels]))
               for p in itertools.permutations(range(k)))


pur = purity(assign, labels, k)

print("=== 动态路由（12 个二维胶囊 -> 3 个输出胶囊，8 次迭代）===")
print("最终输出胶囊（姿态向量）：")
for j in range(k):
    print(f"  v{j} = [{v_final[j, 0]: .3f}, {v_final[j, 1]: .3f}], |v{j}| = {np.linalg.norm(v_final[j]):.3f}")
print(f"每次迭代中心最大位移 = {', '.join(f'{m:.3f}' for m in move)}")
print(f"耦合熵：初始 ln3 = {np.log(3):.4f} -> 最终均值 {ent.mean():.4f}")
print(f"硬分配与真实类别的聚类纯度（对编号置换取最优）= {pur * 100:.1f}%")

# ----------------------------------------------------------------------
# 2. 与最大池化的对照：标量池化只保留一个最大值
# ----------------------------------------------------------------------
norms = np.linalg.norm(U, axis=1)
kept = int(np.argmax(norms))
print("=== 与最大池化对照 ===")
print(f"输入胶囊 12 个（每个 2 维），全局最大池化只保留 1 个标量 {norms[kept]:.3f}")
print(f"被丢弃的姿态向量 = {n - 1} 个；路由则输出 3 个二维向量")
print(f"路由输出模长 = {', '.join(f'{np.linalg.norm(v):.3f}' for v in v_final)}")


# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

ax = axes[0]
colors = ['#1f77b4', '#2ca02c', '#d62728']
centers_orig = (c_final.T @ U) / (c_final.sum(axis=0)[:, None] + 1e-12)
for i in range(n):
    ax.annotate('', xy=centers_orig[assign[i]], xytext=U[i],
                arrowprops=dict(arrowstyle='-|>', color=colors[labels[i]],
                                alpha=0.45, lw=1.0))
for j in range(k):
    ax.scatter(U[labels == j, 0], U[labels == j, 1], s=70,
               color=colors[j], edgecolor='k', zorder=3,
               label=f'input capsule, class {j}')
ax.scatter(centers_orig[:, 0], centers_orig[:, 1], marker='*', s=420, c='gold',
           edgecolor='k', zorder=5, label='routed cluster center')
ax.set_xlabel('pose coordinate 1')
ax.set_ylabel('pose coordinate 2')
ax.set_title('Routing: vectors vote for their center')
ax.legend(fontsize=8, loc='best')
ax.grid(True, ls=':', alpha=0.4)
ax.set_aspect('equal', adjustable='datalim')

ax = axes[1]
im = ax.imshow(c_final.T, aspect='auto', cmap='viridis', vmin=0, vmax=1)
ax.set_yticks(range(k))
ax.set_yticklabels([f'capsule {j}' for j in range(k)])
ax.set_xlabel('input capsule index i')
ax.set_title('Coupling coefficients $c_{ij}$ (block structure)')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

ax = axes[2]
ax.plot(range(1, len(hist)), move, 'o-', color='crimson', lw=2,
        label='max center movement')
ax.set_xlabel('routing iteration')
ax.set_ylabel(r'$\max_j\|v_j^{(t)}-v_j^{(t-1)}\|$')
ax.set_title('Iterations settle the clustering')
ax.grid(True, ls=':', alpha=0.5)
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig('fig_05_02_capsule_routing.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_capsule_routing.png")
