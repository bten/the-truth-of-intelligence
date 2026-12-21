import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def sigmoid_grad(x):
    s = 1.0 / (1.0 + np.exp(-x))
    return s * (1.0 - s)

def relu_grad(x):
    return np.where(x > 0, 1.0, 0.0)

def gelu_grad(x):
    pdf = norm.pdf(x)
    cdf = norm.cdf(x)
    return cdf + x * pdf

np.random.seed(888)
L_depth = 50
dim = 64

x_init = np.random.normal(0, 1.0, dim)
weights = [np.random.normal(0, np.sqrt(2.0/dim), (dim, dim)) for _ in range(L_depth)]

grads_sig = []
grads_relu = []
grads_gelu = []

cur_grad_sig = np.ones(dim)
cur_grad_relu = np.ones(dim)
cur_grad_gelu = np.ones(dim)

for l in reversed(range(L_depth)):
    layer_input = np.random.normal(0, 1.0, dim)

    cur_grad_sig = weights[l].T @ (cur_grad_sig * sigmoid_grad(layer_input))
    grads_sig.append(np.linalg.norm(cur_grad_sig))

    cur_grad_relu = weights[l].T @ (cur_grad_relu * relu_grad(layer_input))
    grads_relu.append(np.linalg.norm(cur_grad_relu))

    cur_grad_gelu = weights[l].T @ (cur_grad_gelu * gelu_grad(layer_input))
    grads_gelu.append(np.linalg.norm(cur_grad_gelu))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

axes[0].semilogy(range(1, L_depth+1), grads_sig, 'r-o', lw=2, label='Sigmoid 激活 (50层骤降至零!)')
axes[0].semilogy(range(1, L_depth+1), grads_relu, 'b--', lw=2, label='ReLU 激活 (保持常数高维直通)')
axes[0].semilogy(range(1, L_depth+1), grads_gelu, 'g-', lw=2.5, label='GELU 激活 (大模型首选稳定回传)')
axes[0].set_title('50 层深层网络反向雅可比梯度连乘衰减实战对比', fontsize=12)
axes[0].set_xlabel('反向回传经历的层数深度 $L$', fontsize=11)
axes[0].set_ylabel('回传梯度向量模长 $\\|\\nabla_x L\\|_2$ (对数坐标)', fontsize=11)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

z_grid = np.linspace(-3.5, 3.5, 300)
axes[1].plot(z_grid, sigmoid_grad(z_grid), 'r-', lw=2.5, label=r'Sigmoid 一阶导数 ($\leq 0.25$, 绝对枯竭)')
axes[1].plot(z_grid, relu_grad(z_grid), 'b--', lw=2.0, label='ReLU 一阶导数 ($x=0$ 尖变跳跃)')
axes[1].plot(z_grid, gelu_grad(z_grid), 'g-', lw=2.5, label='GELU 一阶导数 ($C^\\infty$ 无限连续可微平滑)')
axes[1].axhline(1.0, ls=':', color='k', alpha=0.5)
axes[1].set_title('激活函数一阶偏导数形态与零点平滑性对比', fontsize=12)
axes[1].set_xlabel('神经元激活输入 $z$', fontsize=11)
axes[1].set_ylabel('偏导数值 $\\sigma\'(z)$', fontsize=11)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_02_01.png', dpi=150)
plt.show()
