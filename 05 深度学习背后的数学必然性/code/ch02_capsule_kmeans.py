# -*- coding: utf-8 -*-
"""
第 4 章 4.9 前沿进展：从 K-Means 到 Capsule——动态路由其实就是软聚类

K-Means 用硬分配最小化类内距离：
    L = sum_i min_j ||u_i - v_j||^2
把 min 换成 softmax 的软最小值，并对内积相似度求驻点，就得到迭代格式：
    c_ij = softmax_j(<u_i, v_j / ||v_j||>)
    v_j  = sum_i c_ij u_i
    v_j  <- squash(v_j)
这正是 Capsule 的动态路由。本脚本在同一组二维数据上对照
"K-Means 硬分配" 与 "路由软分配" 的聚类中心、SSE 与耦合熵。

输出：fig_05_02_capsule_kmeans.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(11)


# ----------------------------------------------------------------------
# 1. 数据
# ----------------------------------------------------------------------
true_centers = np.array([[3.0, 0.4], [-2.4, 2.2], [0.4, -3.0]])
X = np.vstack([c + 0.55 * np.random.randn(15, 2) for c in true_centers])
k = 3


def softmax_rows(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def squash(s):
    norm = np.linalg.norm(s, axis=1, keepdims=True)
    return norm ** 2 / (1.0 + norm ** 2) * s / (norm + 1e-12)


def sse(X, centers, assign=None):
    if assign is None:
        assign = np.argmin(((X[:, None] - centers[None]) ** 2).sum(-1), axis=1)
    return float((((X - centers[assign]) ** 2).sum(axis=1)).sum())


# ----------------------------------------------------------------------
# 2. K-Means（硬分配，欧氏距离）
# ----------------------------------------------------------------------
km_centers = [X[np.random.randint(len(X))]]
for _ in range(k - 1):
    d2 = np.min(((X[:, None] - np.array(km_centers)[None]) ** 2).sum(-1), axis=1)
    km_centers.append(X[np.random.choice(len(X), p=d2 / d2.sum())])
km_centers = np.array(km_centers)
km_hist = [km_centers.copy()]
km_iters = 0
for t in range(50):
    d2 = ((X[:, None] - km_centers[None]) ** 2).sum(-1)
    a_km = d2.argmin(axis=1)
    new = np.array([X[a_km == j].mean(axis=0) for j in range(k)])
    km_iters = t + 1
    if np.allclose(new, km_centers, atol=1e-10):
        km_centers = new
        break
    km_centers = new
    km_hist.append(km_centers.copy())
sse_km = sse(X, km_centers, a_km)

# ----------------------------------------------------------------------
# 3. 动态路由（软分配，归一化内积）
# ----------------------------------------------------------------------
v = X[np.random.choice(len(X), k, replace=False)].copy()
route_hist = [v.copy()]
for t in range(10):
    v_hat = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    c = softmax_rows(X @ v_hat.T)
    v = c.T @ X
    route_hist.append(v.copy())

v_hat = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
c_final = softmax_rows(X @ v_hat.T)
a_route = np.argmax(c_final, axis=1)
m_route = (c_final.T @ X) / (c_final.sum(axis=0)[:, None] + 1e-12)
sse_route = sse(X, m_route, np.argmin(((X[:, None] - m_route[None]) ** 2).sum(-1), axis=1))
ent_route = float(-np.sum(c_final * np.log(c_final + 1e-12), axis=1).mean())

cos = np.array([[np.dot(km_centers[i], v_hat[j]) /
                 (np.linalg.norm(km_centers[i]) + 1e-12) for j in range(k)]
                for i in range(k)])
best_cos = cos.max(axis=1)

print("=== K-Means 硬分配 vs 动态路由软分配（45 点，3 类）===")
for j in range(k):
    print(f"K-Means 中心 v{j} = [{km_centers[j, 0]: .3f}, {km_centers[j, 1]: .3f}]")
print("路由中心（未归一化，模长即 '小弟多少'）：")
for j in range(k):
    print(f"  s{j} = [{v[j, 0]: .3f}, {v[j, 1]: .3f}], |s{j}| = {np.linalg.norm(v[j]):.3f}")
print(f"K-Means 迭代次数 = {km_iters}；类内 SSE = {sse_km:.3f}")
print(f"路由软分配加权中心 SSE = {sse_route:.3f}")
print(f"中心方向余弦（每个 K-Means 中心取最接近的路由方向）= {np.round(best_cos, 3)}")
print(f"耦合熵：K-Means 硬分配 = 0.0000，路由软分配均值 = {ent_route:.4f}")
print(f"路由软分配最大耦合系数均值 = {c_final.max(axis=1).mean():.4f}")

# 把路由簇编号对齐到 K-Means 编号，纯为可视化时颜色一致
import itertools
cost = ((m_route[:, None, :] - km_centers[None, :, :]) ** 2).sum(-1)
perm = min(itertools.permutations(range(k)),
           key=lambda p: sum(cost[j, p[j]] for j in range(k)))
c_disp = np.zeros_like(c_final)
for j in range(k):
    c_disp[:, perm[j]] = c_final[:, j]
a_route_disp = np.array([perm[j] for j in a_route])
order = np.lexsort((-c_disp.max(axis=1), a_route_disp))


# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

ax = axes[0]
for j in range(k):
    ax.scatter(X[a_km == j, 0], X[a_km == j, 1], s=40,
               alpha=0.75, label=f'cluster {j}')
ax.scatter(km_centers[:, 0], km_centers[:, 1], marker='X', s=200,
           c='black', zorder=5, label='K-Means center')
ax.set_title(f'K-Means: hard assignment, SSE={sse_km:.2f}')
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.grid(True, ls=':', alpha=0.4); ax.legend(fontsize=8)

ax = axes[1]
for j in range(k):
    alpha = 0.15 + 0.85 * c_final[a_route == j, j]
    ax.scatter(X[a_route == j, 0], X[a_route == j, 1], s=40, alpha=alpha,
               label=f'cluster {j}')
ax.scatter(m_route[:, 0], m_route[:, 1], marker='*', s=380, c='gold',
           edgecolor='k', zorder=5, label='routing center')
ax.set_title(f'Routing: soft assignment, entropy={ent_route:.3f}')
ax.set_xlabel('x')
ax.grid(True, ls=':', alpha=0.4); ax.legend(fontsize=8)

ax = axes[2]
im = ax.imshow(c_disp[order].T, aspect='auto', cmap='viridis', vmin=0, vmax=1)
ax.set_yticks(range(k))
ax.set_yticklabels([f'capsule {j}' for j in range(k)])
ax.set_xlabel('input point (sorted by assignment)')
ax.set_title('Soft coupling $c_{ij}$: block structure')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

fig.tight_layout()
fig.savefig('fig_05_02_capsule_kmeans.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_capsule_kmeans.png")
