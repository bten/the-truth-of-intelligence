# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：求解微分方程的李对称方法
复现 archives/2107、2185：用无穷小生成元 X=xi(x,y)d_x+eta(x,y)d_y 寻找不变量，
把一阶 ODE 降为可分离变量方程。
示例：dy/dx = x + x^3/y 在伸缩 (x,y)->(lambda x, lambda^2 y) 下不变，
生成元 X = x d_x + 2y d_y；不变量 u = y/x^2，化归为 du/d ln x = 1 + u^{-1} - 2u。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 1) 验证伸缩对称性 ---
def rhs(x, y):
    return x + x**3/y
rng = np.random.default_rng(7)
max_res = 0.0
for _ in range(200):
    x, y = rng.uniform(0.5, 2), rng.uniform(0.2, 3)
    lam = rng.uniform(0.7, 1.4)
    res = abs(rhs(lam*x, lam**2*y) - lam*rhs(x, y))
    max_res = max(max_res, res)
print('伸缩对称性 rhs(lambda x, lambda^2 y) - lambda rhs 最大残差 =', max_res)

# --- 2) 不变量 u=y/x^2 的降阶方程：du/ds = 1 + 1/u - 2u, s=ln x ---
def du_ds(s, u):
    return 1 + 1/u[0] - 2*u[0]
s0 = np.log(0.6)
u0 = 0.5/0.6**2
sol_u = solve_ivp(du_ds, [s0, np.log(3.0)], [u0], rtol=1e-10, atol=1e-12, dense_output=True)
s = np.linspace(s0, np.log(3.0), 250)
u = sol_u.sol(s)[0]
x = np.exp(s)
y_reduced = u*x**2

# --- 3) 与原方程数值解对照 ---
sol_y = solve_ivp(lambda xx, yy: [rhs(xx, yy[0])], [0.6, 3.0], [0.5], rtol=1e-10, atol=1e-12, dense_output=True)
y_direct = sol_y.sol(x)[0]
print('降阶解 vs 直接解最大误差 =', np.max(np.abs(y_reduced - y_direct)))

# --- 4) 首次积分守恒 ---
F = (2*y_direct + x**2)*(x**2 - y_direct)**2
print('不变量组合 F 的相对漂移 =', abs(F[-1]-F[0])/abs(F[0]))

# --- 5) 无穷小生成元作用在不变量上应为 0 ---
# X(u) = x*du/dx + 2y*du/dy = x*(-2y/x^3) + 2y*(1/x^2) = 0
xx, yy = 1.7, 0.9
xu = -2*yy/xx**3
yu = 1/xx**2
print('X(u) =', xx*xu + 2*yy*yu)

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(x, y_direct, color='#5470c6', label='直接积分')
ax[0].plot(x, y_reduced, '--', color='#c23531', label='李对称降阶')
ax[0].legend(fontsize=8); ax[0].set_title('两种路径同一解')
ax[1].plot(s, u, color='#2f9e44')
ax[1].set_xlabel('s = ln x'); ax[1].set_ylabel('u = y/x²')
ax[1].set_title('不变量满足可分离方程')
ax[2].plot(x, F/F[0], color='#c23531')
ax[2].set_title('首次积分守恒')
fig.suptitle('李对称：找到生成元 → 找到不变量 → 降阶')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_02_lie_symmetry.png')
fig.savefig(out, dpi=140)
print('已生成', out)
