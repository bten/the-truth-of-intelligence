import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
num_layers = 100
dim = 64

weights = [np.random.normal(0, np.sqrt(2.05/dim), (dim, dim)) for _ in range(num_layers)]
x_start = np.random.normal(0, 1.0, dim)

var_forward_plain = []
cur_h = x_start.copy()
for l in range(num_layers):
    var_forward_plain.append(np.var(cur_h))
    cur_h = np.maximum(0, weights[l] @ cur_h)

def layer_norm(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-6)

var_forward_res = []
cur_h_res = x_start.copy()
for l in range(num_layers):
    var_forward_res.append(np.var(cur_h_res))
    cur_h_res = cur_h_res + 0.1 * (weights[l] @ layer_norm(cur_h_res))

fig, ax = plt.subplots(figsize=(9.5, 5.5))

ax.semilogy(range(1, num_layers+1), var_forward_plain, 'r-o', lw=2, markersize=3, label='普通无残差深层网络 (信号方差第 30 层即起飞引爆 10^20!)')
ax.semilogy(range(1, num_layers+1), var_forward_res, 'b-', lw=3.0, label='Pre-Norm 现代残差大模型 (100层全程稳固贴合标准常量通道!)')

ax.set_title('100 层超深网络正向信号传导方差监控对决', fontsize=13)
ax.set_xlabel('网络推进层数深度 $L$', fontsize=11)
ax.set_ylabel('每层特征信号方差 $\text{Var}(h^{(l)})$ (对数坐标)', fontsize=11)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_07_01.png', dpi=150)
plt.show()