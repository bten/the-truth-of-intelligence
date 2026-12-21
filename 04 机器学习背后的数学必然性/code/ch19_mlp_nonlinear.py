import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

def relu(x):
    return np.maximum(0, x)

x = np.linspace(-2, 2, 5)
W1 = np.array([[1.0], [-1.0]])
W2 = np.array([1.0, 1.0])

hidden = relu(W1 @ x[None, :])
output = W2 @ hidden
print('V形函数 ReLU(x)+ReLU(-x):', output)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

x_plot = np.linspace(-3, 3, 100)
y_lin = x_plot
y_relu = relu(x_plot)
y_vshape = relu(x_plot) + relu(-x_plot)

ax1.plot(x_plot, y_lin, 'b-', label='线性 f(x)=x')
ax1.plot(x_plot, y_relu, 'r-', label='ReLU f(x)=max(0,x)')
ax1.set_title('线性函数 vs ReLU非线性函数', fontsize=14)
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('f(x)', fontsize=12)
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(x_plot, y_vshape, 'g-', lw=3, label='V形函数 ReLU(x)+ReLU(-x)')
ax2.set_title('多层感知机：通过非线性组合表达复杂函数', fontsize=14)
ax2.set_xlabel('x', fontsize=12)
ax2.set_ylabel('f(x)', fontsize=12)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_19_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_04_19_01.png")