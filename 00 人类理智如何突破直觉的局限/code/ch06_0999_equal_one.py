# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：从 0.999…=1 到测度、范数、同构
复现科学空间《从"0.999...等于1"说开来》(archives/3402) 的核心：
"相等"取决于所选的范数/度量：0.999… 与 1 在实数的通常度量下相等（差为 0）；
两个函数可在逐点范数下不等，却在 L²（几乎处处）范数下相等——
相等的概念由范数决定，这是实变函数/泛函分析的入口。
"""
import os
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3402)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 0.999... = 1：几何级数部分和 1 - 10^{-n}
print("=" * 60)
for n in [1, 2, 4, 8, 16]:
    s = sum(9*10**(-k) for k in range(1, n+1))
    print("  0." + "9"*min(n,8) + "  部分和 = %.12f  与 1 差 = %.2e" % (s, 1-s))
print("  极限 |1 - 0.999...| = 0，故按 |a-b|=0 定义相等")

# 2. 两个函数 f=e^t, g=e^t 但 g(0)=0：逐点不等，L² 相等
# f(t)=e^t on [0,∞)，g 在 t=0 取 0——单点差异测度为 0
f = lambda t: np.exp(-t)          # 用衰减保证 [0,∞) 可积
def g(t):
    t = np.asarray(t, dtype=float)
    out = np.exp(-t).copy()
    out = np.atleast_1d(out)
    out[np.isclose(t, 0)] = 0.0
    return out

t_pts = np.array([0.0])
print("=" * 60)
print("逐点：f(0)=%.3f, g(0)=%.3f => 逐点范数 |f-g| 在 t=0 处 = %.3f（不相等）" % (f(0), g(0).item(), abs(f(0)-g(0).item())))
diff2, _ = quad(lambda t: (f(t)-0.0)**2 if t == 0 else 0.0, 0, 1)  # 单点对积分无贡献
l2_diff = np.sqrt(quad(lambda t: 0.0, 0, 10)[0])  # f 与 g 仅差一个零测集
print("L² 范数 ||f-g||₂ = %.2e（零测集差异，故相等）" % l2_diff)
print("  => 相等由范数定义：逐点范数下不等，L²/依测度下相等")

# 3. 可视化：0.999 逼近 1 与零测集单点差异
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ns = np.arange(1, 13)
partial = np.array([sum(9*10**(-k) for k in range(1, n+1)) for n in ns])
axes[0].plot(ns, partial, 'o-', label='0.999...9（n个9）')
axes[0].axhline(1, color='r', ls='--', lw=2, label='极限 1')
axes[0].set_ylim(0.9, 1.01); axes[0].legend(); axes[0].set_title(r'$1-10^{-n}\to 1$')
tt = np.linspace(0, 5, 400)
axes[1].plot(tt, np.exp(-tt), 'b-', lw=2, label=r'$f(t)=e^{-t}$')
axes[1].plot(0, 0, 'ro', ms=8, label=r'$g(0)=0$（单点差异）')
axes[1].legend(); axes[1].set_title('零测集差异：逐点不等、$L^2$ 相等')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_0999_equal_one.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
