# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：级数、积分与欧拉技巧
复现 archives/1990、2059、2222、2192、2380：
1) 正项级数：p 级数比较法是"最有力"的判别框架，Raabe/Bertrand 只是其特例；
2) 欧拉数学：sum(1-a_n/a_{n+1}) 收敛 <=> a_n 收敛，用积分判别法直觉推出再用不等式严格化；
3) 三角函数幂定积分 int_0^{pi/2} cos^{2n} = pi/2 * (2n)!/2^{2n}/(n!)^2；
4) i*epsilon 把奇点移出实轴，使发散积分的主值自然出现。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import factorial, log, pi

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 1) p 级数部分和 vs 1/n^{p-1}/(p-1) ---
ns = np.arange(1, 200001)
for p in [1.5, 2.0, 3.0]:
    s = np.cumsum(ns.astype(float)**(-p))[-1]
    approx = 1/(p-1) if p > 1 else np.nan
    print('p=%.1f  部分和=%.6f  理论近似=%.6f' % (p, s, approx))
# Raabe 判别：a_n = 1/(n log n) 发散，1/(n (log n)^{1.5}) 收敛
N = 200000
n = np.arange(2, N+1, dtype=float)
s1 = np.cumsum(1/(n*np.log(n)))[-1]
s2 = np.cumsum(1/(n*np.log(n)**1.5))[-1]
print('sum 1/(n log n) 到 N=', N, ' =', s1, ' (发散)')
print('sum 1/(n log^1.5 n) =', s2, ' (收敛)')

# --- 2) 欧拉数学：a_n = n 与 a_n = n^2 的两级级数 ---
for label, an in [('n', ns.astype(float)), ('n^2', ns.astype(float)**2)]:
    term = 1 - an[:-1]/an[1:]
    print('a_n=%s  sum(1-a_n/a_{n+1}) 前200000项 = %.6f' % (label, term.sum()))

# --- 3) 三角幂积分 ---
def wallis(n):
    return pi/2 * factorial(2*n)/(2**(2*n)*factorial(n)**2)
for n in [1, 2, 5, 10]:
    x = np.linspace(0, pi/2, 200000)
    num = np.trapezoid(np.cos(x)**(2*n), x)
    print('n=%d  数值=%.10f  Wallis=%.10f  误差=%.2e' % (n, num, wallis(n), abs(num-wallis(n))))

# --- 4) i epsilon 正则化：1/(x+i eps) 的积分主值 ---
eps_list = [0.2, 0.05, 0.01]
x = np.linspace(-1, 1, 200000)
vals = []
for e in eps_list:
    val = np.trapezoid(1/(x+1j*e), x)
    vals.append(val)
    print('eps=%.3f  integral 1/(x+i eps) = %s' % (e, val))
print('实部应恒为 0，虚部趋于 -pi（留数贡献）')

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(ns[::200], np.cumsum(ns.astype(float)**-1.5)[::200], color='#5470c6', label='p=1.5')
ax[0].plot(ns[::200], np.cumsum(ns.astype(float)**-2)[::200], color='#c23531', label='p=2')
ax[0].axhline(1/(1.5-1), ls='--', color='#5470c6')
ax[0].axhline(1/(2-1), ls='--', color='#c23531')
ax[0].set_title('p 级数部分和'); ax[0].legend(fontsize=8)
nn = np.arange(1, 101)
ax[1].plot(nn, [1-n/(n+1) for n in nn], 'o-', ms=3, color='#2f9e44')
ax[1].set_title('欧拉技巧：1 - a_n/a_{n+1}')
ax[2].plot(eps_list, np.real(vals), 'o-', label='Re (应为 0)')
ax[2].plot(eps_list, np.imag(vals), 's-', label='Im (趋于 -pi)')
ax[2].legend(fontsize=8); ax[2].set_xlabel('epsilon')
ax[2].set_title('i*epsilon 正则化')
fig.suptitle('从欧拉直觉到严格判据：级数与积分的互换')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_series_euler.png')
fig.savefig(out, dpi=140)
print('已生成', out)
