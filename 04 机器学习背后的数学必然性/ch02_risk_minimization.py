import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

np.random.seed(123)
n_train = 20
n_test = 100
x_train = np.linspace(0, 1, n_train)
y_train = 2*x_train + 0.3*np.random.randn(n_train)
x_test = np.linspace(0, 1, n_test)
y_test = 2*x_test + 0.3*np.random.randn(n_test)

degrees = [1, 3, 10]
train_errors = []
test_errors = []

for d in degrees:
    coeffs = np.polyfit(x_train, y_train, d)
    y_train_pred = np.polyval(coeffs, x_train)
    y_test_pred = np.polyval(coeffs, x_test)
    train_errors.append(np.mean((y_train - y_train_pred)**2))
    test_errors.append(np.mean((y_test - y_test_pred)**2))
    print(f'多项式次数={d}: 训练误差={train_errors[-1]:.4f}, 测试误差={test_errors[-1]:.4f}')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

x_plot = np.linspace(0, 1, 100)
for d in degrees:
    coeffs = np.polyfit(x_train, y_train, d)
    ax1.plot(x_plot, np.polyval(coeffs, x_plot), label=f'{d}次多项式')
ax1.scatter(x_train, y_train, c='red', label='训练数据')
ax1.set_title('不同复杂度模型的拟合效果', fontsize=14)
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('y', fontsize=12)
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(degrees, train_errors, 'b-o', label='训练误差')
ax2.plot(degrees, test_errors, 'r-o', label='测试误差')
ax2.set_title('过拟合现象：训练误差 vs 测试误差', fontsize=14)
ax2.set_xlabel('模型复杂度（多项式次数）', fontsize=12)
ax2.set_ylabel('均方误差', fontsize=12)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_02_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_04_02_01.png")