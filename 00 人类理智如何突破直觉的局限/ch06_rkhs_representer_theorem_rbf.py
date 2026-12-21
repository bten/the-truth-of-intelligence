import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)
N_pts = 200

theta = np.random.uniform(0, 2*np.pi, N_pts)
r_inner = np.random.normal(1.5, 0.2, N_pts // 2)
r_outer = np.random.normal(4.0, 0.3, N_pts - N_pts // 2)

r_all = np.concatenate([r_inner, r_outer])
X_2d = np.column_stack([r_all * np.cos(theta), r_all * np.sin(theta)])
y_labels = np.concatenate([np.ones(N_pts // 2), -np.ones(N_pts - N_pts // 2)])

gamma_rbf = 0.5
def compute_rbf_kernel_matrix(X1, X2):
    sq_dists = np.sum(X1**2, axis=1).reshape(-1, 1) + np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T)
    return np.exp(-gamma_rbf * sq_dists)

K_train = compute_rbf_kernel_matrix(X_2d, X_2d)

reg_lambda = 0.1
alpha_star = np.linalg.solve(K_train + reg_lambda * np.eye(N_pts), y_labels)

print("=== 再生核希尔伯特空间 (RKHS) 表示定理验证 ===")
print(f"原始特征维度仅仅 2 维，完全无法用任何一根平直直线切开；")
print(f"借助高斯 RBF 核技巧升入无限维函数希尔伯特海空间；")
print(f"仅利用有限 {N_pts} 个训练数据的对偶组合系数 alpha，成功锁定最优判别泛函！")

grid_res = 200
gx = np.linspace(-6, 6, grid_res)
gy = np.linspace(-6, 6, grid_res)
GX, GY = np.meshgrid(gx, gy)
G_coords = np.column_stack([GX.ravel(), GY.ravel()])

K_grid_train = compute_rbf_kernel_matrix(G_coords, X_2d)
preds_grid = (K_grid_train @ alpha_star).reshape(grid_res, grid_res)

fig, ax = plt.subplots(figsize=(8.5, 6.8))

cf = ax.contourf(GX, GY, preds_grid, levels=40, cmap='RdBu', alpha=0.8)
fig.colorbar(cf, ax=ax, label='RKHS 无限维核空间预测打分泛函 $f^*(\\mathbf{x})$')

ax.contour(GX, GY, preds_grid, levels=[0.0], colors='yellow', linewidths=3.5, linestyles='-')

ax.scatter(X_2d[y_labels == 1, 0], X_2d[y_labels == 1, 1], c='red', edgecolors='k', s=45, label='内圈正类别 ($y=+1$)')
ax.scatter(X_2d[y_labels == -1, 0], X_2d[y_labels == -1, 1], c='blue', edgecolors='k', s=45, label='外圈负类别 ($y=-1$)')

ax.set_title('再生核希尔伯特空间奇迹：无限维投影升维切分，表示定理降维绝杀', fontsize=13)
ax.set_xlabel('特征维度 $x_1$', fontsize=11); ax.set_ylabel('特征维度 $x_2$', fontsize=11)
ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_00_06_01.png', dpi=150)
plt.show()