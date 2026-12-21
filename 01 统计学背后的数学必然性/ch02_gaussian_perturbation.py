# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：高斯型积分的微扰展开三部曲
复现科学空间《高斯型积分的微扰展开（一/二/三）》(archives/3217,3241,3280)：
目标 I(ε)=∫e^{-a x²-ε x⁴}dx。三种近似：
  (一) 直接幂级数（渐近级数，收敛半径 0）
  (一) 变易常数 A=(a+√(a²+6ε))/2 的封闭近似 sqrt(2π/(a+√(a²+6ε)))
  (二) 指数中逐阶展开 A=a+a₁ε+a₂ε²+a₃ε³，a₁=3/(2a),a₂=-39/(8a³),a₃=657/(16a⁵)
数值用高精度 quad 作真值，比较三种近似在不同 ε 下的相对误差。
"""
import os
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

a = 1.0

def truth(eps):
    return quad(lambda x: np.exp(-a*x*x - eps*x**4), -np.inf, np.inf)[0]

def closed(eps):
    """(一) 变易常数封闭近似"""
    return np.sqrt(2*np.pi/(a + np.sqrt(a*a + 6*eps)))

def series_direct(eps, K):
    """(一) 直接幂级数 sqrt(π/a) Σ (-1)^n c_n (ε/a²)^n，c_n=(4n)!/(n! 4^n ... )"""
    # 用矩 <x^{4n}> = (4n-1)!!/(2a)^{2n}，项 = (-ε)^n/n! * ∫x^{4n}e^{-ax²}
    s = 0.0
    for n in range(K+1):
        m = quad(lambda x: x**(4*n)*np.exp(-a*x*x), -np.inf, np.inf)[0]
        s += (-eps)**n/math.factorial(n)*m
    return s

import math
def series_exponent(eps):
    """(二) 指数逐阶展开的一阶近似 sqrt(π/(a+3ε/(2a)))"""
    A = a + 1.5*eps/a - 39.0/8*eps**2/a**3 + 657.0/16*eps**3/a**5
    return np.sqrt(np.pi/A) if A > 0 else np.nan

eps_vals = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 5.0])
print("=" * 60)
print("ε        真值        封闭近似(一)   逐阶近似(二)   直接级数(3项)   直接级数(6项)")
for eps in eps_vals:
    t = truth(eps)
    print("  %4.2f  %9.6f  %10.4f%%  %10.4f%%  %10.2f%%  %10.2f%%" % (
        eps, t,
        100*abs(closed(eps)-t)/t,
        100*abs(series_exponent(eps)-t)/t,
        100*abs(series_direct(eps, 2)-t)/t,
        100*abs(series_direct(eps, 5)-t)/t))

# 渐近级数：项数越多，有效半径越小（大 ε 时高阶项反而发散）
print("=" * 60)
print("渐近级数失效演示：ε=a²=1 时，逐项累加的真值偏差")
t = truth(1.0)
partial = 0.0
for n in range(7):
    m = quad(lambda x: x**(4*n)*np.exp(-a*x*x), -np.inf, np.inf)[0]
    partial += (-1.0)**n/math.factorial(n)*m
    print("  取到第 %d 项：部分和=%.6f  相对偏差=%.2f%%" % (n, partial, 100*abs(partial-t)/t))

# 可视化
ef = np.linspace(0.001, 3, 120)
tv = np.array([truth(e) for e in ef])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(ef, tv, 'k-', lw=2, label='真值(quad)')
axes[0].plot(ef, [closed(e) for e in ef], 'b--', label='封闭近似(一)')
axes[0].plot(ef, [series_exponent(e) for e in ef], 'r--', label='逐阶近似(二)')
axes[0].legend(); axes[0].set_title('两种近似 vs 真值')
axes[1].semilogy(eps_vals, [100*abs(closed(e)-truth(e))/truth(e) for e in eps_vals], 'o-', label='封闭')
axes[1].semilogy(eps_vals, [100*abs(series_exponent(e)-truth(e))/truth(e) for e in eps_vals], 'o-', label='逐阶')
axes[1].legend(); axes[1].set_title('相对误差(%)'); axes[1].set_xlabel('ε')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_gaussian_perturbation.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
