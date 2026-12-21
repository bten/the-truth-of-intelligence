import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(666)

N = 5000
X = np.random.laplace(0, 1, N)
Y = 2.0 * X + np.random.laplace(0, 0.5, N)

skew_x = np.mean((X - np.mean(X))**3) / np.std(X)**3
skew_y = np.mean((Y - np.mean(Y))**3) / np.std(Y)**3

res_yx = Y - np.poly1d(np.polyfit(X, Y, 1))(X)
res_xy = X - np.poly1d(np.polyfit(Y, X, 1))(Y)

skew_res_yx = np.mean((res_yx - np.mean(res_yx))**3) / np.std(res_yx)**3
skew_res_xy = np.mean((res_xy - np.mean(res_xy))**3) / np.std(res_xy)**3

print("=== LiNGAM 非高斯定向与 NOTEARS ===")
print(f"X 偏度 = {skew_x:.4f}")
print(f"Y 偏度 = {skew_y:.4f}")
print(f"Y = aX + e 残差偏度 = {skew_res_yx:.4f}")
print(f"X = bY + e 残差偏度 = {skew_res_xy:.4f}")
print(f"LiNGAM 判定：X -> Y" if np.abs(skew_res_yx) < np.abs(skew_res_xy) else f"LiNGAM 判定：Y -> X")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(X, Y, alpha=0.3, color='gray')
axes[0].set_title('X-Y 散点图（非高斯数据）', fontsize=12)
axes[0].grid(True, alpha=0.3)

axes[1].hist(res_yx, bins=30, alpha=0.5, color='mediumseagreen', label='Y=aX+e 残差')
axes[1].hist(res_xy, bins=30, alpha=0.5, color='crimson', label='X=bY+e 残差')
axes[1].set_title('回归残差偏度对比', fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_08_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_08_01.png")
