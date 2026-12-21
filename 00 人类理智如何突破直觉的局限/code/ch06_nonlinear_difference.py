# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：非线性差分方程的隐函数解
复现科学空间《一个非线性差分方程的隐函数解》(3696)：
a_{n+1}=a_n+1/a_n^2 -> 立方变换 x_n=a_n^3 -> 引入校正 f(x)=-ln x+5/(6x)+...
使递推变为等差数列 x_{n+1}+f(x_{n+1})=x_n+f(x_n)+3。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3696)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 数值迭代原递推
N = 300
a = np.empty(N+1); a[1] = 1.0
for n in range(1, N):
    a[n+1] = a[n] + 1.0/a[n]**2
x = a**3
ns = np.arange(1, N+1)

# 2. 隐式解：x_n + f(x_n) = 3(n-2) + (8 + f(8))，f(x)=-ln x+5/(6x)
def f_corr(v):
    return -np.log(v) + 5.0/(6.0*v) + 2.0/(3.0*v**2)

def implicit_x(n):
    c = 3*(n-2) + (8 + f_corr(8.0))
    return brentq(lambda z: z + f_corr(z) - c, max(c-20, 1.1), c+20)

# 3. 显式渐近式 x_n = 3n + a + ln n + (6a+6 ln n -5)/(18n) + ...
a_const = 1.1352558473155037  # 文中给出的极限值 a
explicit = 3*ns + a_const + np.log(ns)

print("=" * 60)
print("隐式解 vs 数值迭代（x_n=a_n^3）：")
for n in [3, 5, 10, 50, 200]:
    xi = implicit_x(n)
    print("  n=%3d 数值=%12.5f 隐式=%12.5f 相对误差=%.2e" % (n, x[n], xi, abs(xi-x[n])/x[n]))
print("极限值 a = lim(x_n-3n-ln n) 数值估计 = %.10f（文中 %.10f）" %
      (x[N]-3*N-np.log(N), a_const))
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
sel = ns[ns <= 60]
axes[0].plot(sel, x[sel], 'b-', lw=2, label='数值迭代')
axes[0].plot(sel, [implicit_x(int(n)) for n in sel], 'r--', label='隐式解')
axes[0].set_title('隐式解几乎全程等精度'); axes[0].legend(); axes[0].set_xlabel('n')
axes[1].plot(ns, x[:len(ns)]-3*ns-np.log(ns), 'g-', lw=1.5)
axes[1].axhline(a_const, color='r', ls='--', label='a=1.13526')
axes[1].set_title('极限常数 a 的收敛'); axes[1].legend(); axes[1].set_xlabel('n')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_nonlinear_difference.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
