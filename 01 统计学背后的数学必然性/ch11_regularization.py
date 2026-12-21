import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import lasso_path

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(14.5, 6))

b1 = np.linspace(-2.5, 2.5, 300)
b2 = np.linspace(-2.5, 2.5, 300)
B1, B2 = np.meshgrid(b1, b2)

ols_center = np.array([1.8, 1.2])
Loss_surface = 1.5*(B1 - ols_center[0])**2 + 0.8*(B2 - ols_center[1])**2 - 1.2*(B1 - ols_center[0])*(B2 - ols_center[1])

ax = axes[0]
ax.contour(B1, B2, Loss_surface, levels=[0.2, 0.8, 1.8, 3.2, 5.0], colors='gray', linestyles='--')

theta = np.linspace(0, 2*np.pi, 200)
ax.plot(np.cos(theta), np.sin(theta), 'b-', lw=2.5, label='Ridge L2 圆形边界')
ax.plot(0.85, 0.52, 'bo', markersize=9, label='Ridge 平滑非零切点')

ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], 'r-', lw=2.5, label='Lasso L1 尖顶菱形边界')
ax.plot(1.0, 0.0, 'r*', markersize=14, label='Lasso 尖顶切点 (精确置零)')

ax.plot(ols_center[0], ols_center[1], 'kx', markersize=10, mew=2.5, label='无约束 OLS 谷底解')
ax.axhline(0, color='k', ls=':', alpha=0.3)
ax.axvline(0, color='k', ls=':', alpha=0.3)
ax.set_title('为什么 Lasso 具备特征置零能力？几何切点理论对比', fontsize=12)
ax.set_xlabel('特征权重 beta1', fontsize=11)
axes[0].set_ylabel('特征权重 beta2', fontsize=11)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.2)

np.random.seed(42)
N_s, p_dim = 100, 8
X_high = np.random.normal(0, 1, (N_s, p_dim))
true_weights = np.array([5.0, -3.5, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
y_high = X_high @ true_weights + np.random.normal(0, 0.5, N_s)

alphas_grid, coefs_path, _ = lasso_path(X_high, y_high, n_alphas=100)

ax2 = axes[1]
for idx in range(p_dim):
    if idx < 3:
        ax2.plot(np.log10(alphas_grid), coefs_path[idx, :], lw=2.5, label=f'真实驱动特征 #{idx+1}')
    else:
        ax2.plot(np.log10(alphas_grid), coefs_path[idx, :], ls='--', alpha=0.5, color='gray')

ax2.set_title('Lasso 参数收缩路径：随着 lambda 增加无关噪音率先归零', fontsize=12)
ax2.set_xlabel('对数正则化罚参 log10(lambda)', fontsize=11)
ax2.set_ylabel('回归权重估计', fontsize=11)
ax2.plot([], [], 'k--', alpha=0.5, label='其余 5 个纯噪音特征')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_11_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_11_01.png")
