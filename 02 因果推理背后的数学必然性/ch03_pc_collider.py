import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

N = 5000
X = np.random.normal(0, 1, N)
Y = np.random.normal(0, 1, N)
Z = X + Y + np.random.normal(0, 0.5, N)

corr_xy = np.corrcoef(X, Y)[0, 1]

def partial_corr(x, y, z):
    res_xz = x - np.poly1d(np.polyfit(z, x, 1))(z)
    res_yz = y - np.poly1d(np.polyfit(z, y, 1))(z)
    return pearsonr(res_xz, res_yz)[0]

p_corr_xy_z = partial_corr(X, Y, Z)

print("=== L2.2 基于独立性判断的因果发现 ===")
print(f"X 与 Y 原始相关系数 = {corr_xy:.4f}")
print(f"以 Z 为条件的偏相关系数 = {p_corr_xy_z:.4f}")
print("PC 算法判定：此处为对撞 V-Structure X -> Z <- Y！")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(X, Y, alpha=0.3, color='gray')
axes[0].set_title(f'X-Y 原始散点图 (r={corr_xy:.3f})', fontsize=12)
axes[0].grid(True, alpha=0.3)

res_xz = X - np.poly1d(np.polyfit(Z, X, 1))(Z)
res_yz = Y - np.poly1d(np.polyfit(Z, Y, 1))(Z)
axes[1].scatter(res_xz, res_yz, alpha=0.3, color='dodgerblue')
axes[1].set_title(f'条件 Z 后的偏残差图 (r={p_corr_xy_z:.3f})', fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_03_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_03_01.png")
