import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

X = np.c_[np.ones(5), np.arange(5)]
y = np.array([1, 2, 2.9, 4.1, 5.2])
w = np.linalg.inv(X.T @ X) @ X.T @ y

print('闭式解参数:', w)
print('预测:', X @ w)

fig, ax = plt.subplots(figsize=(10, 6))

x_plot = np.linspace(-0.5, 5, 100)
y_plot = w[0] + w[1] * x_plot

ax.scatter(X[:,1], y, c='red', s=80, label='原始数据')
ax.plot(x_plot, y_plot, 'b-', lw=2, label=f'最小二乘拟合线: y={w[0]:.2f}+{w[1]:.2f}x')

for i in range(5):
    ax.plot([X[i,1], X[i,1]], [y[i], w[0] + w[1] * X[i,1]], 'g--', lw=1.5)

ax.set_title('最小二乘回归：数据点到拟合线的垂直距离', fontsize=14)
ax.set_xlabel('x', fontsize=12)
ax.set_ylabel('y', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_07_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_04_07_01.png")