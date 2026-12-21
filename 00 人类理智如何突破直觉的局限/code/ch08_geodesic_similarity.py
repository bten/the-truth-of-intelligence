# -*- coding: utf-8 -*-
"""
从局部到全局：语义相似度的测地线距离
  - 训练出的相似度只在局部准确，远距离时数值不可比；
  - 用 k 近邻图保留局部距离，再用 Dijkstra 求图上最短路，得到测地线距离；
  - 在弯曲的一维流形上比较欧氏距离与测地线距离对真实弧长的逼近。

参考：苏剑林《从局部到全局：语义相似度的测地线距离》
      https://spaces.ac.cn/archives/9368

运行：python ch08_geodesic_similarity.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(12)
n = 140
theta = np.linspace(0.0, 1.5 * np.pi, n)
pts = np.stack([np.cos(theta), np.sin(theta)], axis=1) + 0.005 * rng.normal(size=(n, 2))
arc = np.abs(theta[:, None] - theta[None, :])          # 真实测地线（半径 1 的弧长）
E = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)

# k 近邻图：只保留每个点的 k 个最近邻，边权为欧氏距离
k = 8
adj = np.full((n, n), np.inf)
for i in range(n):
    idx = np.argsort(E[i])[1:k + 1]
    adj[i, idx] = E[i, idx]
adj = np.minimum(adj, adj.T)
np.fill_diagonal(adj, 0.0)


def dijkstra(s, W):
    """O(n^2) 的 Dijkstra，返回源点 s 到所有点的最短路长度。"""
    dist = np.full(n, np.inf)
    dist[s] = 0.0
    used = np.zeros(n, dtype=bool)
    for _ in range(n):
        cand = np.where(used, np.inf, dist)
        u = int(np.argmin(cand))
        if not np.isfinite(cand[u]):
            break
        used[u] = True
        dist = np.minimum(dist, dist[u] + W[u])
    return dist


G = np.array([dijkstra(s, adj) for s in range(n)])
iu = np.triu_indices(n, 1)
eu = E[iu]
gu = G[iu]
au = arc[iu]
print("点数 n=%d，kNN 的 k=%d" % (n, k))
print("图上最短路全部有限 =", bool(np.all(np.isfinite(gu))))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


for name, lo, hi in [("近距离 0.2<arc<0.6", 0.2, 0.6), ("远距离 arc>2.5", 2.5, 99.0)]:
    m = (au >= lo) & (au < hi)
    e_err = np.mean(np.abs(eu[m] - au[m]) / au[m])
    g_err = np.mean(np.abs(gu[m] - au[m]) / au[m])
    print("%s：欧氏相对误差 %.6f，测地线相对误差 %.6f"
          % (name, e_err, g_err))

m_far = au > 2.5
print("远距离对的欧氏/弧长平均比值 = %.6f" % np.mean(eu[m_far] / au[m_far]))
print("全部点对 Spearman：欧氏 %.6f，测地线 %.6f"
      % (spearman(eu, au), spearman(gu, au)))
print("远距离点对 Spearman：欧氏 %.6f，测地线 %.6f"
      % (spearman(eu[m_far], au[m_far]), spearman(gu[m_far], au[m_far])))

# 超参数 k 的影响
print("\nk 对远距离相对误差的影响：")
for kk in (3, 5, 8, 12):
    adj2 = np.full((n, n), np.inf)
    for i in range(n):
        idx = np.argsort(E[i])[1:kk + 1]
        adj2[i, idx] = E[i, idx]
    adj2 = np.minimum(adj2, adj2.T)
    np.fill_diagonal(adj2, 0.0)
    G2 = np.array([dijkstra(s, adj2) for s in range(n)])
    g2 = G2[iu]
    print("  k=%2d  远距离误差 %.6f" % (kk, np.mean(np.abs(g2[m_far] - au[m_far]) / au[m_far])))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
sc = axes[0].scatter(pts[:, 0], pts[:, 1], c=G[0], cmap='viridis', s=22)
axes[0].scatter(pts[0, 0], pts[0, 1], c='r', marker='*', s=120, label='源点')
axes[0].set_aspect('equal')
axes[0].set_title('从源点出发的图测地线距离')
axes[0].legend()
plt.colorbar(sc, ax=axes[0], fraction=0.046)

axes[1].scatter(au, eu, s=4, alpha=0.35, label='欧氏距离')
axes[1].scatter(au, gu, s=4, alpha=0.6, label='测地线距离')
axes[1].plot([0, au.max()], [0, au.max()], 'k--', lw=1, label='y = 弧长')
axes[1].set_xlabel('真实弧长')
axes[1].set_ylabel('估计距离')
axes[1].set_title('局部距离拼出全局测地线')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_00_08_geodesic.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_00_08_geodesic.png")
