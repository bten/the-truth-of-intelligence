# -*- coding: utf-8 -*-
"""
WGAN新方案：通过梯度归一化来实现L约束
参考：https://spaces.ac.cn/archives/8757
  - ReLU 网络是分段线性的，局部 ∇D 是常向量（这里逐点解析计算，不用差分）；
  - 令 D̂ = D/(|D|+‖∇D‖)（ICCV）或 D̂ = D‖∇D‖/(‖∇D‖²+ε)（WACV）；
  - 前者保证 |D̂|<=1 且 ‖∇D̂‖<=1，后者在每段内 ‖∇D̂‖≈1；
  - 代价：D̂ 在折点处不连续（连续函数除以不连续梯度）。
运行：python ch10_grad_norm_wgan.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(8757)
width = 32
W1 = rng.normal(scale=1.2, size=(1, width))
b1 = rng.normal(scale=0.3, size=width)
W2 = rng.normal(scale=1.2, size=(width, width))
b2 = rng.normal(scale=0.3, size=width)
W3 = rng.normal(scale=1.2, size=(width, 1))
b3 = rng.normal(scale=0.1, size=1)


def grad_D(x):
    """解析的局部梯度：逐点用 ReLU 掩码把线性链乘起来。"""
    pre1 = x[:, None] * W1 + b1
    m1 = pre1 > 0
    h1 = np.maximum(pre1, 0)
    pre2 = h1 @ W2 + b2
    m2 = pre2 > 0
    v = m1 * W1[0]                       # d pre1/dx
    u = (W2.T @ v.T).T                   # d pre2/dx
    u = u * m2
    return u @ W3[:, 0]


x = np.linspace(-4, 4, 40001)
y = np.maximum(np.maximum(x[:, None] * W1 + b1, 0) @ W2 + b2, 0) @ W3 + b3
y = y[:, 0]
g = grad_D(x)

dhat = y / (np.abs(y) + np.abs(g) + 1e-12)
eps = 1e-6
dhat_w = y * np.abs(g) / (g ** 2 + eps)
# 段内解析导数：d/dx [D/(|D|+|g|)] = g|g|/(|D|+|g|)^2
ddhat = g * np.abs(g) / (np.abs(y) + np.abs(g) + 1e-12) ** 2
ddhat_w = g * np.abs(g) / (g ** 2 + eps)

# 折点位置（两层 ReLU 的预激活穿零点）
kinks = []
pre1 = x[:, None] * W1 + b1
h1 = np.maximum(pre1, 0)
pre2 = h1 @ W2 + b2
for arr in [pre1, pre2]:
    for j in range(arr.shape[1]):
        idx = np.where(np.diff(np.sign(arr[:, j])) != 0)[0]
        kinks += list(0.5 * (x[idx] + x[idx + 1]))
kinks = np.array(sorted(kinks))
kinks = kinks[(kinks > -3.95) & (kinks < 3.95)]

print('归一化前：max|∇D| = %.2f（谱范数上界 ∏‖W_l‖₂ = %.2f）'
      % (np.max(np.abs(g)),
         np.linalg.norm(W1, 2) * np.linalg.norm(W2, 2) * np.linalg.norm(W3, 2)))
print('ICCV 方案：max|D̂| = %.4f，max|∇D̂| = %.4f，约束违反 = %.1e'
      % (np.max(np.abs(dhat)), np.max(np.abs(ddhat)),
         max(0.0, np.max(np.abs(ddhat)) - 1)))
ok = np.abs(g) > 0.05
print('WACV 方案：在 |∇D|>0.05 的段内 max|∇D̂| = %.4f（应 ≈1）'
      % np.max(np.abs(ddhat_w[ok])))

jump = []
for k in kinks:
    i = np.searchsorted(x, k)
    jump.append(abs(dhat[min(i + 3, len(x) - 1)] - dhat[max(i - 3, 0)]))
print('折点最大跳变：|ΔD̂| = %.4f（D 连续而 D̂ 不连续）' % np.max(jump))
print('随机点梯度惩罚 E(‖∇D‖-1)^2 = %.2f（归一化前，软约束代价很大）'
      % np.mean((np.abs(g) - 1) ** 2))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax0 = axes[0]
ax0.plot(x, y, color='tab:blue', label='$D(x)$')
ax0.set_xlabel('x'); ax0.set_ylabel('$D(x)$', color='tab:blue')
ax0.tick_params(axis='y', colors='tab:blue')
for k in kinks[:10]:
    ax0.axvline(k, color='gray', ls=':', lw=0.6)
ax1 = ax0.twinx()
ax1.plot(x, dhat, color='tab:orange', lw=1,
         label=r'$\hat D=D/(|D|+\|\nabla D\|)$')
ax1.set_ylabel(r'$\hat D(x)$', color='tab:orange')
ax1.tick_params(axis='y', colors='tab:orange')
ax1.set_ylim(-1.1, 1.1)
ax0.set_title('(a) 归一化判别器：折点处出现跳变')
lines = ax0.get_lines()[:1] + ax1.get_lines()[:1]
ax0.legend(lines, [l.get_label() for l in lines], fontsize=8, loc='lower right')
ax0.grid(alpha=0.3)

axes[1].semilogy(x, np.abs(g), label=r'$|\nabla D|$')
axes[1].semilogy(x, np.abs(ddhat), label=r'$|\nabla \hat D|$ (ICCV)')
axes[1].semilogy(x, np.abs(ddhat_w), label=r'$|\nabla \hat D|$ (WACV)')
axes[1].axhline(1, color='k', ls='--', lw=1, label='L 常数 1')
axes[1].set_xlabel('x'); axes[1].set_ylabel('梯度范数')
axes[1].set_title('(b) 归一化后梯度范数被压到 1 以下')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')
axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))
plt.tight_layout()
plt.savefig('fig_05_10_grad_norm_wgan.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_grad_norm_wgan.png')
