import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

np.random.seed(42)
N_points = 600

t_roll = np.random.uniform(1.5 * np.pi, 4.5 * np.pi, N_points)
y_roll = np.random.uniform(0, 15, N_points)

X_3d = np.zeros((N_points, 3))
X_3d[:, 0] = t_roll * np.cos(t_roll)
X_3d[:, 1] = y_roll
X_3d[:, 2] = t_roll * np.sin(t_roll)

src_idx = np.argmin(t_roll)

euclidean_dists = np.linalg.norm(X_3d - X_3d[src_idx], axis=1)

k_neighbors = 8
dist_mat = np.zeros((N_points, N_points))
for i in range(N_points):
    dists = np.linalg.norm(X_3d - X_3d[i], axis=1)
    nearest_idx = np.argsort(dists)[1 : k_neighbors+1]
    for j in nearest_idx:
        dist_mat[i, j] = dists[j]
        dist_mat[j, i] = dists[j]

graph_sparse = csr_matrix(dist_mat)
geodesic_dists = dijkstra(csgraph=graph_sparse, indices=src_idx, directed=False)

fig = plt.figure(figsize=(14.5, 5.5))

ax1 = fig.add_subplot(121, projection='3d')
p1 = ax1.scatter(X_3d[:,0], X_3d[:,1], X_3d[:,2], c=euclidean_dists, cmap='Spectral', s=25)
ax1.scatter(X_3d[src_idx,0], X_3d[src_idx,1], X_3d[src_idx,2], color='black', s=120, marker='*', label='起点基准点')
ax1.set_title('直接用 3D 欧氏直尺测距：硬生生穿模割透流形\n(卷层相隔变近，颜色断层杂乱)', fontsize=11.5)
fig.colorbar(p1, ax=ax1, shrink=0.6, label='欧式穿模距离 $\\|x - x_0\\|_2$')

ax2 = fig.add_subplot(122, projection='3d')
p2 = ax2.scatter(X_3d[:,0], X_3d[:,1], X_3d[:,2], c=geodesic_dists, cmap='Spectral', s=25)
ax2.scatter(X_3d[src_idx,0], X_3d[src_idx,1], X_3d[src_idx,2], color='black', s=120, marker='*', label='起点基准点')
ax2.set_title('黎曼测地距离 (Geodesic Distance)：顺着流形切空间表层\n(极其平顺无缝展现从内向外卷展的真实时空弧长!)', fontsize=11.5)
fig.colorbar(p2, ax=ax2, shrink=0.6, label='黎曼流形测地距离 $d_{\\mathcal{M}}(x, x_0)$')

plt.tight_layout()
plt.savefig('fig_00_02_01.png', dpi=150)