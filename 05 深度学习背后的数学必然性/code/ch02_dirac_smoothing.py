# -*- coding: utf-8 -*-
"""
第 2 章 2.12 前沿进展：用狄拉克函数构造非光滑函数的光滑近似

核心恒等式（δ 的筛选性质）：
    ∫ f(y) δ(x-y) dy = f(x)

若 φ_σ(x) ≈ δ(x) 是 δ 的光滑近似（核宽 σ），则
    f_σ(x) = ∫ f(y) φ_σ(x-y) dy
是 f 的光滑近似。对 f 只要求分段连续即可。

高斯核 φ_σ(u) = (1/(√(2π)σ)) e^{-u²/(2σ²)} 下有两个解析结果：
    sign_σ(x) = ∫ sign(y) φ_σ(x-y) dy = erf(x/(√2 σ))
    abs_σ(x)  = ∫ |y| φ_σ(x-y) dy
              = x erf(x/(√2 σ)) + √(2/π) σ e^{-x²/(2σ²)}
（abs 的式子也等于 x(2Φ(x/σ)-1) + 2σ ϕ(x/σ)。）

注：ReLU 也可由同一框架得到：
    max(x,0) = x θ(x)，θ 用 sigmoid 近似 -> Swish；用高斯 CDF 近似 -> GeLU；
    直接对 max(·,0) 做高斯卷积 -> (1/2)[x erf(x/(√2σ)) + x + √(2/π)σ e^{-x²/(2σ²)}]。

本脚本量化"核宽 σ 对 sign/abs 光滑化误差"的影响：
    fig_05_02_dirac_smoothing.png
"""

import numpy as np
import matplotlib.pyplot as plt
from math import erf

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

erf_vec = np.vectorize(erf)


def sign_smooth(x, sigma):
    """sign 的高斯光滑近似：erf(x/(√2 σ))"""
    return erf_vec(x / (np.sqrt(2.0) * sigma))


def abs_smooth(x, sigma):
    """|x| 的高斯光滑近似：x·erf(x/(√2σ)) + √(2/π)·σ·e^{-x²/(2σ²)}"""
    return (x * erf_vec(x / (np.sqrt(2.0) * sigma))
            + np.sqrt(2.0 / np.pi) * sigma * np.exp(-x * x / (2.0 * sigma ** 2)))


# 评价网格
x = np.linspace(-5.0, 5.0, 4001)
sign_true = np.sign(x)
abs_true = np.abs(x)


def l2_error(func, target, sigma):
    """离散 L2 误差：sqrt(∫ (f_σ - f)² dx)"""
    diff = func(x, sigma) - target
    return np.sqrt(np.trapezoid(diff ** 2, x))


# 扫描核宽 σ
sigmas = np.logspace(-1.5, 0.5, 40)      # 0.032 ~ 3.16
err_sign = np.array([l2_error(sign_smooth, sign_true, s) for s in sigmas])
err_abs = np.array([l2_error(abs_smooth, abs_true, s) for s in sigmas])

# 幂律拟合 log(err) ~ slope * log(σ)
slope_sign = np.polyfit(np.log(sigmas), np.log(err_sign), 1)[0]
slope_abs = np.polyfit(np.log(sigmas), np.log(err_abs), 1)[0]

print("=== 狄拉克核宽 σ 与光滑化误差（高斯核，L2 on [-5,5]）===")
print(f"sign 的误差衰减指数 ≈ σ^{slope_sign:.3f}（间断点处误差 O(1)，故 L2 ~ σ^{{1/2}}）")
print(f"abs  的误差衰减指数 ≈ σ^{slope_abs:.3f}（逐点误差 O(σ)，L2 范数 ~ σ^{{3/2}}）")
print(f"σ=0.5：sign 误差 = {l2_error(sign_smooth, sign_true, 0.5):.5f}，"
      f"abs 误差 = {l2_error(abs_smooth, abs_true, 0.5):.5f}")
print(f"abs_σ(0) = √(2/π)σ，当 σ=1 时为 {np.sqrt(2.0 / np.pi):.5f}（与 |0|=0 的偏差）")

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

ax = axes[0]
ax.plot(x, sign_true, 'k--', lw=1.3, label=r'$\mathrm{sign}(x)$')
ax.plot(x, sign_smooth(x, 1.0), color='crimson', lw=2.0, label=r'$\sigma=1.0$')
ax.plot(x, sign_smooth(x, 0.3), color='royalblue', lw=2.0, label=r'$\sigma=0.3$')
ax.plot(x, abs_true / 3.0, 'k:', lw=1.3, label=r'$|x|/3$ (scaled)')
ax.plot(x, abs_smooth(x, 1.0) / 3.0, color='darkorange', lw=1.6, ls='--')
ax.plot(x, abs_smooth(x, 0.3) / 3.0, color='seagreen', lw=1.6, ls='--')
ax.set_xlabel('x')
ax.set_ylabel('Value')
ax.set_title('Gaussian smoothing of sign and |x|')
ax.grid(True, ls=':', alpha=0.5)
ax.legend(fontsize=8.5)

ax = axes[1]
ax.loglog(sigmas, err_sign, color='crimson', lw=2.0, marker='o', ms=3,
          label=fr'sign error ($\propto \sigma^{{{slope_sign:.2f}}}$)')
ax.loglog(sigmas, err_abs, color='royalblue', lw=2.0, marker='s', ms=3,
          label=fr'$|x|$ error ($\propto \sigma^{{{slope_abs:.2f}}}$)')
ax.set_xlabel(r'Kernel width  $\sigma$')
ax.set_ylabel('L2 error on [-5, 5]')
ax.set_title(r'Error vs. kernel width: $\sigma \to 0$ recovers $f$')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig('fig_05_02_dirac_smoothing.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_dirac_smoothing.png")
