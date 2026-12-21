# -*- coding: utf-8 -*-
"""
第 2 章 2.11 前沿进展：SquarePlus —— 运算最简单的 ReLU 光滑近似

    SquarePlus_b(x) = (x + sqrt(x^2 + b)) / 2,   b > 0

b -> 0 时严格退化为 ReLU(x)=max(x,0)：
    max(x,0) = (x + |x|)/2 = (x + sqrt(x^2))/2
在根号内加 b 只是为了在 x=0 附近避开除零并让函数光滑。

性质：
    d/dx  = (1/2)(1 + x/sqrt(x^2+b)) > 0            （单调递增，恒大于 ReLU）
    d²/dx² = b / (2 (x^2+b)^{3/2}) > 0              （凸）
只用到加、乘、除、开方，不含 exp/log。

与 SoftPlus = log(1+e^x) 的逼近：
    SquarePlus_b >= SoftPlus 对所有 x 成立  <=>  b >= 4 log²2 ≈ 1.921812
    min-max 最优核宽 b* ≈ 1.523821，此时最大误差 ≈ 0.075931

本脚本用纯 numpy 做黄金分割搜索复现 b*，并画逼近误差曲线：
    fig_05_02_squareplus.png
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


def squareplus(x, b):
    return 0.5 * (x + np.sqrt(x * x + b))


def softplus(x):
    # log(1+e^x) 的数值稳定写法
    return np.logaddexp(0.0, x)


# 评价网格：足够宽、足够密
x = np.linspace(-10.0, 10.0, 40001)
sp = softplus(x)

# 对给定 b，计算与 SoftPlus 的最大绝对误差
def max_err(b):
    return np.max(np.abs(squareplus(x, b) - sp))

# 黄金分割搜索 b ∈ [1e-3, 4]，最小化 max_err(b)
lo, hi = 1e-3, 4.0
phi = (np.sqrt(5.0) - 1.0) / 2.0
c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
fc, fd = max_err(c), max_err(d)
for _ in range(120):
    if fc < fd:
        hi, d, fd = d, c, fc
        c = hi - phi * (hi - lo)
        fc = max_err(c)
    else:
        lo, c, fc = c, d, fd
        d = lo + phi * (hi - lo)
        fd = max_err(d)
b_star = 0.5 * (lo + hi)
err_star = max_err(b_star)

# 阈值：b >= 4 log²2 时 SquarePlus 处处不低于 SoftPlus
b_threshold = 4.0 * np.log(2.0) ** 2
min_gap = np.min(squareplus(x, b_threshold) - sp)

# 与 ReLU 的最大误差（在 x=0 处取到 sqrt(b)/2）
err_relu = np.max(np.abs(squareplus(x, b_star) - np.maximum(x, 0.0)))

print("=== SquarePlus 逼近质量（数值搜索）===")
print(f"min-max 最优 b*        = {b_star:.6f}")
print(f"对应的最大误差          = {err_star:.6f}")
print(f"阈值 4log²2            = {b_threshold:.6f}，此时 min(SquarePlus-SoftPlus) = {min_gap:.3e}")
print(f"b=b* 时与 ReLU 的最大误差 = {err_relu:.6f}（x=0 处 sqrt(b*)/2）")
print(f"SquarePlus 在 x=0 的斜率 = {0.5:.1f}（ReLU 在 0 处不可导）")

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

ax = axes[0]
xs = np.linspace(-4.0, 4.0, 2001)
ax.plot(xs, np.maximum(xs, 0.0), 'k--', lw=1.6, label='ReLU')
ax.plot(xs, softplus(xs), color='seagreen', lw=2.0, label='SoftPlus')
ax.plot(xs, squareplus(xs, b_star), color='crimson', lw=2.2,
        label=f'SquarePlus, $b^*$={b_star:.4f}')
ax.plot(xs, squareplus(xs, b_threshold), color='royalblue', lw=1.6, ls=':',
        label=f'SquarePlus, $b=4\\log^2 2$')
ax.set_xlabel('x')
ax.set_ylabel('Activation value')
ax.set_title('SquarePlus: an algebraic smooth ReLU')
ax.grid(True, ls=':', alpha=0.5)
ax.legend(fontsize=9)

ax = axes[1]
ax.plot(xs, np.abs(squareplus(xs, b_star) - softplus(xs)), color='crimson', lw=2.0,
        label=r'$|$SquarePlus$-$SoftPlus$|$')
ax.plot(xs, np.abs(squareplus(xs, b_star) - np.maximum(xs, 0.0)), color='royalblue',
        lw=2.0, label=r'$|$SquarePlus$-$ReLU$|$')
ax.axhline(err_star, color='crimson', ls=':', lw=1.2,
           label=f'max err vs SoftPlus = {err_star:.4f}')
ax.set_xlabel('x')
ax.set_ylabel('Absolute error')
ax.set_title('Approximation error of SquarePlus')
ax.grid(True, ls=':', alpha=0.5)
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig('fig_05_02_squareplus.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_squareplus.png")
