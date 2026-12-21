import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

def f(x):
    return x**2 - 4*x + 3

def gradient_descent(x0, lr, iterations):
    x = x0
    path = [x]
    for _ in range(iterations):
        grad = 2*x - 4
        x = x - lr * grad
        path.append(x)
    return np.array(path)

x_vals = np.linspace(-2, 6, 100)
y_vals = f(x_vals)

fig, axes = plt.subplots(1, 2, figsize=(12,5))
axes[0].plot(x_vals, y_vals, 'b-', label='目标函数')
path_small = gradient_descent(5, 0.1, 10)
axes[0].plot(path_small, f(path_small), 'ro-', label='小学习率')
axes[0].set_title('梯度下降（小学习率）')
axes[0].set_xlabel('x')
axes[0].set_ylabel('f(x)')
axes[0].legend()

axes[1].plot(x_vals, y_vals, 'b-', label='目标函数')
path_large = gradient_descent(5, 0.51, 5)
axes[1].plot(path_large, f(path_large), 'go-', label='大学习率')
axes[1].set_title('梯度下降（大学习率震荡）')
axes[1].set_xlabel('x')
axes[1].set_ylabel('f(x)')
axes[1].legend()
plt.savefig('fig_04_21_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_21_01.png')