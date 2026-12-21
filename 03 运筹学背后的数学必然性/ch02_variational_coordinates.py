# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：借助变分法变换坐标
复现科学空间《借助变分法变换坐标》(archives/3181)：
直接把作用量 S=∫L dt 换坐标再变分，比直接对 Euler-Lagrange 方程换坐标简单。
例：二维谐振子作用量 S=∫[½(ẋ²+ẏ²)-½ω²(x²+y²)]dt，换到极坐标
S=∫[½(ṙ²+r²θ̇²)-½ω²r²]dt，变分得 r̈=rθ̇²-ω²r, d(r²θ̇)/dt=0（角动量守恒）。
数值验证：直角坐标解与极坐标解一致；角动量 r²θ̇ 守恒。
"""
import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

omega = 1.0
T = 12.0
t_eval = np.linspace(0, T, 600)
# 初始条件：直角坐标 x0=1,y0=0, vx0=0, vy0=0.8
x0, y0, vx0, vy0 = 1.0, 0.0, 0.0, 0.8

# 直角坐标 ODE：ẍ=-ω²x, ÿ=-ω²y
def f_cart(t, s):
    x, y, vx, vy = s
    return [vx, vy, -omega**2*x, -omega**2*y]
sol_c = solve_ivp(f_cart, [0, T], [x0, y0, vx0, vy0], t_eval=t_eval, rtol=1e-10, atol=1e-12)
xc, yc = sol_c.y[0], sol_c.y[1]

# 极坐标 ODE（变分所得）：r̈ = rθ̇² - ω² r；d(r²θ̇)/dt=0
r0 = np.hypot(x0, y0)
th0 = np.arctan2(y0, x0)
rd0 = (x0*vx0+y0*vy0)/r0
L0 = x0*vy0 - y0*vx0          # 角动量 r²θ̇
thd0 = L0/r0**2
def f_polar(t, s):
    r, th, rd, thd = s
    return [rd, thd, r*thd**2 - omega**2*r, -2*rd*thd/r]  # 由 d(r²θ̇)/dt=0 得 θ̈=-2ṙθ̇/r
sol_p = solve_ivp(f_polar, [0, T], [r0, th0, rd0, thd0], t_eval=t_eval, rtol=1e-10, atol=1e-12)
rp, thp = sol_p.y[0], sol_p.y[1]
xp, yp = rp*np.cos(thp), rp*np.sin(thp)

print("=" * 60)
print("直角坐标解 vs 极坐标变分解：最大位置偏差 = %.2e" % np.hypot(xc-xp, yc-yp).max())
L = rp**2*sol_p.y[3]
print("角动量 r²θ̇：初值=%.8f  全程最大波动=%.2e（守恒）" % (L0, np.abs(L-L0).max()))

# 与解析解对比（各向同性谐振子：x(t)=x0 cos ωt + (vx0/ω) sin ωt）
xa = x0*np.cos(omega*t_eval) + vx0/omega*np.sin(omega*t_eval)
ya = y0*np.cos(omega*t_eval) + vy0/omega*np.sin(omega*t_eval)
print("极坐标解 vs 解析解：最大偏差 = %.2e" % np.hypot(xp-xa, yp-ya).max())

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(xc, yc, 'b-', label='直角坐标')
axes[0].plot(xp, yp, 'r--', label='极坐标变分')
axes[0].set_aspect('equal'); axes[0].legend(); axes[0].set_title('两种坐标同一轨迹')
axes[1].plot(t_eval, rp, label='r(t)'); axes[1].plot(t_eval, thp, label='θ(t)')
axes[1].legend(); axes[1].set_title('极坐标变量')
axes[2].plot(t_eval, L, 'g-'); axes[2].axhline(L0, color='k', ls='--')
axes[2].set_title(r'角动量 $r^2\dot\theta$ 守恒')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_02_variational_coordinates.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
