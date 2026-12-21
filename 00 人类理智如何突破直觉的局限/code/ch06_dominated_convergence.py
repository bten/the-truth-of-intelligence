# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：勒贝格控制收敛定理——何时能交换极限与积分
复现科学空间《勒贝格控制收敛定理》(archives/3194) 的核心辨析：
例1 ∫_0^1 n^2 x/(1+n^4 x^4) dx -> π/4，但点态极限为 0，无一致可积控制，极限与积分不可交换；
例2 ∫_0^1 n^3 x/(1+n^4 x^2) dx，用 AM-GM 找到控制函数 x^{-1/2}（可积），可以交换 -> 得 0。
数值验证：例1 积分值趋于 π/4 而非点态极限积分 0；例2 控制函数确实主导被积函数。
"""
import os
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3194)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ns = [2, 4, 8, 16, 32, 64]
print("=" * 60)
print("例1: I_n = ∫_0^1 n²x/(1+n⁴x⁴) dx，解析值 = (1/2)arctan(n²)")
for n in ns:
    val, _ = quad(lambda x: n**2*x/(1+n**4*x**4), 0, 1)
    print("  n=%3d  I_n=%.6f  解析=%.6f" % (n, val, 0.5*np.arctan(n**2)))
print("  n→∞ 时 I_n → π/4 = %.6f，而逐点极限 f(x)=0 的积分 = 0" % (np.pi/4))
print("  => 无控制函数，极限与积分【不可】交换")

# 例2：验证 AM-GM 控制 n³x/(1+n⁴x²) <= x^{-1/2}
print("=" * 60)
print("例2: AM-GM 控制 n³x/(1+n⁴x²) <= x^{-1/2}")
x = np.linspace(1e-4, 1, 1000)
for n in [10, 100, 1000]:
    lhs = n**3*x/(1+n**4*x**2)
    rhs = x**(-0.5)
    print("  n=%4d  max(f - 控制) = %.2e  (应 <= 0)" % (n, (lhs-rhs).max()))

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
xx = np.linspace(0, 1, 600)
for n in [4, 16, 64]:
    axes[0].plot(xx, n**2*xx/(1+n**4*xx**4), label='n=%d' % n)
axes[0].axhline(0, color='k', lw=0.5)
axes[0].set_title('例1：质量向原点集中，点态极限 0 但积分 → π/4')
axes[0].legend()
axes[1].plot(x, 1000**3*x/(1+1000**4*x**2), label=r'$n=10^3$ 被积函数')
axes[1].plot(x, x**(-0.5), 'r--', lw=2, label=r'控制函数 $x^{-1/2}$')
axes[1].set_ylim(0, 8); axes[1].legend(); axes[1].set_title('例2：AM-GM 给出可积控制')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_dominated_convergence.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
