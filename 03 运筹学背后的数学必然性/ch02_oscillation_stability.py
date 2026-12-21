# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：振动、稳定性与一维弹簧
复现 archives/2232、2471、2430、2434：
1) Kapitza 倒立单摆的有效势 U_eff = g cos(theta) + (h^2 omega^2/4) sin^2(theta)，
   稳定条件 h^2 omega^2 > 2g；
2) 分离频率近似 theta(t) ≈ theta0 cos(Omega t) + h theta0 cos(omega t)，
   Omega^2 = (h^2 omega^2/2 - g)/l；
3) 一维弹簧波方程 X_tt = beta^2 X_xixi 的达朗贝尔解与数值 PDE 对照。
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

g, l, h = 10.0, 1.0, 0.01
omega = 500.0
# 对本文方程 theta''+[(h omega^2/l)cos - g/l] sin(theta)=0，倒立位 theta=pi+phi 附近：
# phi'' + [g/l - (h omega^2/l) cos(omega t)] phi = 0，
# 高频平均给出 Omega^2 = g/l + h^2 omega^2/(2 l^2)。
Omega2 = g/l + h*h*omega*omega/(2*l*l)
Omega = np.sqrt(Omega2)
phi0 = -0.1
print('高频驱动强度 h omega^2 =', h*omega*omega, ' 重力 g =', g)
print('平均慢频率 Omega =', Omega, ' 理论周期 =', 2*np.pi/Omega)

def mathieu(t, y):
    theta, dtheta = y
    return [dtheta, -(h*omega*omega*np.cos(omega*t) - g)/l*np.sin(theta)]

t = np.linspace(0, 8.0, 40001)
sol = solve_ivp(mathieu, [0, 8.0], [np.pi+phi0+h*phi0, 0.0],
                t_eval=t, rtol=1e-8, atol=1e-10, max_step=0.004)
theta_num = sol.y[0]
# 滑动平均滤掉高频抖动，再带相位网格搜索慢频率
win = int(2*np.pi/omega/(t[1]-t[0]))
phi_slow = np.convolve(theta_num-np.pi, np.ones(win)/win, mode='same')
sl = slice(600, -600)
best = None
for Of in np.linspace(0.5, 8.0, 1501):
    M = np.column_stack([np.cos(Of*t[sl]), np.sin(Of*t[sl])])
    coef = np.linalg.lstsq(M, phi_slow[sl], rcond=None)[0]
    err = np.mean((phi_slow[sl] - M@coef)**2)
    if best is None or err < best[0]:
        best = (err, Of, coef)
Omega_fit, A_fit = best[1], best[2][0]
theta_sep = np.pi + A_fit*np.cos(Omega_fit*t) + h*phi0*np.cos(omega*t)
print('数值拟合 Omega =', Omega_fit, ' 与理论相对误差 =', abs(Omega_fit-Omega)/Omega)
print('分离频率近似与数值解最大差 =', np.max(np.abs(theta_num-theta_sep)))

# 不稳定对照：降低 omega，使 h^2 omega^2 < 2g
omega_bad = 100.0
sol_bad = solve_ivp(lambda tt, y: [y[1], -(h*omega_bad**2*np.cos(omega_bad*tt)-g)/l*np.sin(y[0])],
                    [0, 8.0], [1.0, 0.0], t_eval=t, rtol=1e-8, max_step=0.01)
print('不稳定参数末态 |theta| =', abs(sol_bad.y[0][-1]))

# --- 一维弹簧波方程：达朗贝尔解 + 有限差分 ---
beta, Nx, Nt = 1.0, 200, 400
xi = np.linspace(0, 1, Nx)
dx = xi[1]-xi[0]
dt_ = 0.4*dx/beta
X0 = np.sin(np.pi*xi)
V0 = np.zeros_like(xi)
X_prev = X0.copy()
X_cur = X0 + dt_*V0
r = (beta*dt_/dx)**2
for _ in range(Nt):
    X_next = 2*X_cur - X_prev + r*(np.roll(X_cur, -1) - 2*X_cur + np.roll(X_cur, 1))
    X_next[0] = X_next[-1] = 0.0
    X_prev, X_cur = X_cur, X_next
X_exact = np.cos(beta*np.pi*Nt*dt_)*np.sin(np.pi*xi)
print('波方程有限差分误差 =', np.max(np.abs(X_cur-X_exact)))

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(t, theta_num, lw=.7, color='#5470c6', label='数值解')
ax[0].plot(t, theta_sep, lw=.7, color='#c23531', label='分离频率近似')
ax[0].set_title('稳定倒立摆：慢振动 + 高频抖动')
ax[0].legend(fontsize=8)
ax[1].plot(t, sol_bad.y[0], color='#2f9e44')
ax[1].set_title('不稳定参数：倒立摆倒下')
ax[2].plot(xi, X_cur, color='#5470c6', label='有限差分')
ax[2].plot(xi, X_exact, '--', color='#c23531', label='达朗贝尔解')
ax[2].legend(fontsize=8); ax[2].set_title('一维弹簧波方程')
fig.suptitle('高频稳定化与分离频率：从 Mathieu 方程到波动方程')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_02_oscillation_stability.png')
fig.savefig(out, dpi=140)
print('已生成', out)
