# -*- coding: utf-8 -*-
"""
WGAN的成功，可能跟Wasserstein距离没啥关系
参考：https://spaces.ac.cn/archives/8244
  - W1 的对偶形式 sup_{‖D‖_L<=1} E_p[D]-E_q[D]；没有 L 约束，这个 sup 是 +∞；
  - 也就是说“W 距离”作为可优化的目标，本身就是由 Lipschitz 约束定义的；
  - 另一方面，精确的 W1 并不奖励模糊（模糊越大 W1 越大），
    所以 WGAN 的模糊只能来自“没把 W 近似好”＋欧氏度量，而不是 W 本身。
运行：python ch10_wgan_lipschitz.py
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

rng = np.random.default_rng(8244)
n = 4000
P = rng.normal(0.0, 1.0, n)
Q = rng.normal(1.0, 1.0, n)          # 平移 1 的两个高斯

# 1) 精确 W1（一维：排序后逐点相减）
w1 = np.mean(np.abs(np.sort(P) - np.sort(Q)))
# 用 CDF 恒等式再算一次：W1 = ∫|F_P-F_Q|dx
grid = np.linspace(-6, 8, 400001)
FP = np.searchsorted(np.sort(P), grid, side='right') / n
FQ = np.searchsorted(np.sort(Q), grid, side='right') / n
w1_cdf = np.trapezoid(np.abs(FP - FQ), grid)
print('精确 W1：排序法 %.6f，CDF 积分 %.6f' % (w1, w1_cdf))

# 2) 对偶间隙：线性 D(x)=w x（L 常数 = |w|）
mean_gap = P.mean() - Q.mean()
gaps = [abs(w * mean_gap) for w in (1, 4, 16)]
print('线性 D 的对偶间隙：w=1 -> %.3f，w=4 -> %.3f，w=16 -> %.3f（无约束时 -> ∞）'
      % tuple(gaps))

# 3) 取到 W1 的 1-Lipschitz 势函数：phi(x)=∫ sign(F_Q-F_P) dt
phi = np.cumsum(np.sign(FQ - FP)) * (grid[1] - grid[0])
phi -= phi.mean()
gap_star = np.interp(P, grid, phi).mean() - np.interp(Q, grid, phi).mean()
print('1-Lipschitz 最优 D*：对偶间隙 %.6f，与 W1 的相对偏差 %.2e'
      % (gap_star, abs(gap_star - w1) / w1))

# 4) 精确 W1 是否奖励模糊？把样本按比例 λ 向 0 收缩
lams = np.linspace(0.5, 1.0, 11)
ws = [np.mean(np.abs(np.sort(P) - np.sort(lam * P))) for lam in lams]
print('W1(P, 0.5P) = %.4f，W1(P, 0.7P) = %.4f，W1(P, P) = %.4f'
      % (ws[0], ws[4], ws[-1]))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
names = ['$w=1$', '$w=4$', '$w=16$', r'1-Lipschitz $D^*$']
vals = gaps + [gap_star]
colors = ['tab:gray', 'tab:orange', 'tab:red', 'tab:green']
bars = axes[0].barh(names, vals, color=colors)
axes[0].bar_label(bars, fmt='%.2f', padding=3, fontsize=8)
axes[0].set_xscale('log')
axes[0].set_xlim(0.5, 40)
axes[0].set_xlabel('对偶间隙 $\\mathbb{E}_P[D]-\\mathbb{E}_Q[D]$')
axes[0].set_title('(a) 无 L 约束时间隙随斜率线性增长')
axes[0].grid(alpha=0.3, axis='x', which='both')
axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))

axes[1].plot(lams, ws, 'o-', color='tab:blue')
axes[1].set_xlabel(r'对比度 $\lambda$（$0.5$ 最模糊，$1$ 为原样本）')
axes[1].set_ylabel(r'$W_1(P,\lambda P)$')
axes[1].set_title('(b) 精确 $W_1$ 不奖励模糊：越糊越大')
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_wgan_lipschitz.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_wgan_lipschitz.png')
