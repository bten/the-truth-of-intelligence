# -*- coding: utf-8 -*-
"""
第 2 章 2.15 前沿进展：狄拉克函数的级数逼近——用光滑函数列逼近点质量

多项式型狄拉克序列（苏剑林，https://spaces.ac.cn/archives/4187）：
    delta_n(x) = (1-x^2)^n / I_n,  |x| <= 1
               = 0,                |x| > 1
    I_n = ∫_{-1}^{1} (1-x^2)^n dx = sqrt(pi) Gamma(n+1) / Gamma(n+3/2)
峰值 delta_n(0) = 1/I_n ~ sqrt(n/pi)。

余弦型狄拉克序列：
    delta_n(x) = cos^n(x) / J_n,   |x| <= pi/2
    J_n = ∫_{-pi/2}^{pi/2} cos^n x dx
        = sqrt(pi) Gamma((n+1)/2) / Gamma((n+2)/2)
峰值 ~ sqrt(n/(2 pi))。

本脚本核验：
  1. 归一化 ∫ delta_n = 1 与峰值闭式；
  2. 对检验函数 f(x)=exp(x)，积分 P_n(x)=∫ f(y) delta_n(x-y) dy 收敛到 f(x)，
     误差 ~ 1/n（光滑 f、对称核的二阶矩 ~ 1/n）；
  3. x != 0 处 delta_n(x) -> 0（点质量向原点集中）。

运行：python ch02_dirac_series.py
"""

import os
from math import gamma, lgamma, pi, sqrt, exp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def I_poly(n):
    """∫_{-1}^{1} (1-x^2)^n dx 的闭式（用 lgamma 避免 Gamma 溢出）。"""
    return sqrt(pi) * exp(lgamma(n + 1.0) - lgamma(n + 1.5))


def J_cos(n):
    """∫_{-pi/2}^{pi/2} cos^n x dx 的闭式。"""
    return sqrt(pi) * exp(lgamma((n + 1.0) / 2.0) - lgamma((n + 2.0) / 2.0))


def delta_poly(x, n):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = np.abs(x) <= 1.0
    out[m] = (1.0 - x[m] ** 2) ** n / I_poly(n)
    return out


def delta_cos(x, n):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = np.abs(x) <= pi / 2.0
    out[m] = np.cos(x[m]) ** n / J_cos(n)
    return out


def conv_poly(f, x0, n, N=400001):
    """P_n(x0) = ∫ f(y) delta_n(x0-y) dy，y 取在 delta_n 的支撑内。"""
    lo, hi = max(-1.0, x0 - 1.0), min(1.0, x0 + 1.0)
    y = np.linspace(lo, hi, N)
    return np.trapezoid(f(y) * delta_poly(x0 - y, n), y)


def conv_cos(f, x0, n, N=400001):
    lo, hi = max(-pi / 2.0, x0 - pi / 2.0), min(pi / 2.0, x0 + pi / 2.0)
    y = np.linspace(lo, hi, N)
    return np.trapezoid(f(y) * delta_cos(x0 - y, n), y)


f = np.exp
x0 = 0.3
ns = np.array([5, 10, 20, 40, 80, 160])

print("=== 1. 归一化与峰值 ===")
x_grid = np.linspace(-1.0, 1.0, 800001)
for n in [5, 20, 100, 200]:
    mass = np.trapezoid(delta_poly(x_grid, n), x_grid)
    peak = delta_poly(np.array([0.0]), n)[0]
    print(f"n={n:4d}: ∫delta_n = {mass:.12f}, 峰值 = {peak:.6f}, "
          f"闭式 1/I_n = {1.0/I_poly(n):.6f}, sqrt(n/pi) = {sqrt(n/pi):.6f}")

print("\n=== 2. 检验函数 f(x)=exp(x)，x0=0.3 的积分收敛 ===")
err_poly = []
err_cos = []
for n in ns:
    pp = conv_poly(f, x0, n)
    pc = conv_cos(f, x0, n)
    err_poly.append(abs(pp - f(x0)))
    err_cos.append(abs(pc - f(x0)))
    print(f"n={n:4d}: poly P_n={pp:.10f} err={abs(pp-f(x0)):.3e} | "
          f"cos P_n={pc:.10f} err={abs(pc-f(x0)):.3e}")

err_poly = np.array(err_poly)
err_cos = np.array(err_cos)
slope_poly = np.polyfit(np.log(ns), np.log(err_poly), 1)[0]
slope_cos = np.polyfit(np.log(ns), np.log(err_cos), 1)[0]
print(f"误差幂律拟合：poly ≈ n^{slope_poly:.3f}, cos ≈ n^{slope_cos:.3f}")

print("\n=== 3. x != 0 处趋于 0 ===")
for n in [10, 50, 100, 200]:
    print(f"n={n:4d}: delta_n(0.5) = {delta_poly(np.array([0.5]), n)[0]:.6e}, "
          f"delta_n(0.9) = {delta_poly(np.array([0.9]), n)[0]:.6e}")

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

ax = axes[0]
xg = np.linspace(-1.0, 1.0, 4001)
for n, c in [(2, 'tab:gray'), (10, 'tab:orange'), (50, 'tab:blue'), (200, 'crimson')]:
    ax.plot(xg, delta_poly(xg, n), color=c, lw=2.0, label=fr'$n={n}$')
ax.set_xlabel('x')
ax.set_ylabel(r'$\delta_n(x)$')
ax.set_title(r'Polynomial bump $\delta_n(x)=(1-x^2)^n/I_n$')
ax.set_ylim(0, 9.5)
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

ax = axes[1]
ax.loglog(ns, err_poly, 'o-', color='tab:blue', lw=2.0,
          label=fr'poly family (slope {slope_poly:.2f})')
ax.loglog(ns, err_cos, 's--', color='tab:orange', lw=2.0,
          label=fr'cosine family (slope {slope_cos:.2f})')
ref = err_poly[0] * (ns / ns[0]) ** (-1.0)
ax.loglog(ns, ref, 'k:', lw=1.2, label=r'reference $n^{-1}$')
ax.set_xlabel('n')
ax.set_ylabel(r'$|P_n(x_0)-f(x_0)|$')
ax.set_title(r'Test-function convergence at $x_0=0.3$, $f=e^x$')
ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=9)

fig.tight_layout()
out = os.path.join(HERE, 'fig_05_02_dirac_series.png')
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"\n图片已保存: {out}")
