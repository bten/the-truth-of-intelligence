# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：结果恒为整数的多项式
复现 archives/3103：证明 f(x)=⅓x³+⅕x⁵+7/15·x 对整数 x 恒为整数，
方法是作差分 f(x)−f(x−1)=x⁴−2x³+3x²−2x+1（整系数），故 f(x)=Σ_{t=1}^x (整系数多项式) 必为整数。
推广：Σ_{p∈P} x^p/p + (1−Σ1/p)x 恒为整数（P 为有限素数集）。
数值验证：对大量整数 x 验证 f(x) 为整数且差分是整系数多项式。
"""
import os
import math
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def f(x):
    return Fraction(x**3, 3) + Fraction(x**5, 5) + Fraction(7*x, 15)

# --- 1) 整值验证 ---
xs = list(range(-20, 21))
vals = [f(x) for x in xs]
all_int = all(v.denominator == 1 for v in vals)
print("=" * 62)
print("整值多项式 f(x)=⅓x³+⅕x⁵+7/15·x：x=−20..20 全部为整数 =", all_int)
print("  f(1)=%s, f(2)=%s, f(7)=%s" % (f(1), f(2), f(7)))

# --- 2) 差分 = 整系数多项式 x⁴−2x³+3x²−2x+1 ---
def diff_exact(x):
    return f(x) - f(x-1)
def diff_poly(x):
    return x**4 - 2*x**3 + 3*x**2 - 2*x + 1
print("=" * 62)
match = all(diff_exact(x) == diff_poly(x) for x in range(-10, 11))
print("差分 f(x)−f(x−1) = x⁴−2x³+3x²−2x+1（整系数）：逐点吻合 =", match)
print("  → f(x)=Σ_{t=1}^x(t⁴−2t³+3t²−2t+1)，整系数逐项求和必为整数")

# --- 3) 推广：P={2,3,5} 的情形 ---
P = [2, 3, 5]
def g(x):
    s = sum(Fraction(x**p, p) for p in P)
    coef = 1 - sum(Fraction(1, p) for p in P)
    return s + coef*x
g_int = all(g(x).denominator == 1 for x in range(-30, 31))
print("=" * 62)
print("推广 Σx^p/p+(1−Σ1/p)x（P={2,3,5}）：x=−30..30 全为整数 =", g_int)

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
xv = np.arange(-6, 7)
yv = [float(f(x)) for x in xv]
axes[0].bar(xv, yv, color='tab:blue')
axes[0].axhline(0, color='k', lw=0.5)
axes[0].set_xlabel('x'); axes[0].set_ylabel('f(x)'); axes[0].set_title('整值多项式：f(x) 恒为整数')

dx = np.arange(-5, 6)
dy = [float(diff_exact(x)) for x in dx]
axes[1].plot(dx, dy, 'o-', color='tab:green', label='差分')
axes[1].plot(dx, [diff_poly(x) for x in dx], '--', color='red', label='x⁴−2x³+3x²−2x+1')
axes[1].set_xlabel('x'); axes[1].legend(fontsize=8); axes[1].set_title('差分是整系数多项式')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_integer_polynomial.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
