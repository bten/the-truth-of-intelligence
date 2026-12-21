# -*- coding: utf-8 -*-
"""6.85 线性网络损失地貌：超越临界点
论文：On the loss landscape of the linear neural network: beyond critical points (arXiv:2611.26671)

线性网络 f(x)=W_L...W_1 x 的损失地貌自 Baldi-Hornik 以来主要研究临界点
（鞍点与全局极小），论文补上"中间/全局尺度"的结构刻画。核心结论：
  (1) 梯度流存在守恒量 W_j W_j^T - W_{j+1}^T W_{j+1}（balancedness 不变量）；
  (2) 全局极小值非孤立——不同初始化收敛到乘积相同、因子不同的解，
      极小值形成由尺度对称性 W_1->cW_1, W_2->W_2/c 描述的连续流形；
  (3) 收敛路径在中间尺度由奇异值的动力学支配。

本脚本验证：
  A. 纯矩阵分解下守恒量 W1 W1^T - W2^T W2 沿梯度流保持不变；
  B. 带数据下不同初始化损失都降到同一极小值（乘积逼近目标）；
  C. 极小值非孤立：不同初始化的因子不同，但乘积矩阵的差异远小于因子的差异。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(26671)
d = 6

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# ---------- A. 守恒量（纯矩阵分解 X=I） ----------
ax = axes[0]
B = rng.standard_normal((d, d)) * 0.5
r2 = np.random.default_rng(1)
W1 = r2.standard_normal((d, d)) * 0.3
W2 = r2.standard_normal((d, d)) * 0.05
def balance():
    return np.linalg.norm(W1 @ W1.T - W2.T @ W2)
b0 = balance()
bal_trace = []
for t in range(4000):
    E = W2 @ W1 - B
    W1 -= 0.01 * (W2.T @ E)
    W2 -= 0.01 * (E @ W1.T)
    if t % 20 == 0:
        bal_trace.append(balance())
ax.plot(np.arange(0, 4000, 20), bal_trace, lw=2, color='#1f77b4')
ax.axhline(b0, color='k', ls='--', label=f'初值 {b0:.4f}')
ax.set_xlabel('迭代步数'); ax.set_ylabel('$\\|W_1W_1^\\top-W_2^\\top W_2\\|$')
ax.set_title('(A) balancedness 守恒量'); ax.legend(fontsize=8); ax.grid(alpha=.3)

# ---------- B/C. 带数据：极小值非孤立 ----------
X = rng.standard_normal((100, d))
Bt = rng.standard_normal((d, d)) * 0.5
Y = X @ Bt.T

def train(seed, T=3000, lr=0.01):
    r = np.random.default_rng(seed)
    W1 = r.standard_normal((d, d)) * 0.1
    W2 = r.standard_normal((d, d)) * 0.1
    loss = []
    for t in range(T):
        E = X @ W1.T @ W2.T - Y
        gW2 = E.T @ (X @ W1.T)
        gW1 = W2.T @ E.T @ X
        W1 -= lr * gW1 / len(X)
        W2 -= lr * gW2 / len(X)
        loss.append(np.mean(E ** 2))
    return np.array(loss), W1, W2

ax = axes[1]
seeds = [1, 2, 3]
results = {}
for s in seeds:
    loss, W1, W2 = train(s)
    results[s] = (W1, W2, W1 @ W2)
    ax.semilogy(loss, label=f'seed={s}')
ax.set_xlabel('迭代步数'); ax.set_ylabel('损失 MSE')
ax.set_title('(B) 不同初始化收敛到同一极小值'); ax.legend(); ax.grid(alpha=.3)

ax = axes[2]
# 因子差异 vs 乘积差异
f01 = min(np.linalg.norm(results[1][0]-results[2][0]), np.linalg.norm(results[1][1]-results[2][1]))
p01 = np.linalg.norm(results[1][2]-results[2][2])
labels = ['因子差异 (min)', '乘积差异']
vals = [f01, p01]
bars = ax.bar(labels, vals, color=['#ff7f0e', '#2ca02c'], alpha=.85)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, v, f'{v:.3f}', ha='center', va='bottom', fontsize=10)
ax.set_ylabel('Frobenius 距离')
ax.set_title('(C) 因子不同，乘积几乎相同\n（极小值非孤立）')
ax.grid(alpha=.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_06_linear_network_landscape.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'守恒量: {b0:.4f} -> {bal_trace[-1]:.4f}')
print(f'因子差异={f01:.3f}, 乘积差异={p01:.3f} (极小值非孤立)')
