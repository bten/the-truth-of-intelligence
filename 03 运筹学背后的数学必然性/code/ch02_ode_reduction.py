# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：已知特解求通解 + 拟齐次微分方程
复现 archives/2644、2083、2096：
1) 二阶方程已知一个特解 phi，第二个线性无关解 x=phi*int(exp(-int a)/phi^2)dt；
2) n 阶线性方程组已知 n-1 个特解，补一个任意向量 xi 后把方程化为三角系统逐级积分；
3) 拟齐次方程 dy/dx = x + x^3/y 的首次积分 (2y+x^2)(x^2-y)^2 = C。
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

# --- 1) 二阶降阶 ---
# 取 a(t)=0, b(t)=-1 -> x'' - x = 0，已知特解 phi=e^t，第二解应为 e^{-t}
t = np.linspace(-2, 2, 300)
phi = np.exp(t)
# 数值积分后减去积分常数 0.5*exp(4)，得到 -0.5*exp(-2t)
I_num = np.array([np.trapezoid(1/phi[:i+1]**2, t[:i+1]) for i in range(len(t))])
I = I_num - 0.5*np.exp(4)          # 减去积分常数
x2 = phi*I
print('数值积分 vs 解析原函数 -0.5e^{-2t} 最大差 =', np.max(np.abs(I + 0.5*np.exp(-2*t))))
resid = np.gradient(np.gradient(x2, t), t) - x2
print('二阶降阶第二解残差最大 =', np.max(np.abs(resid[5:-5])),
      ' 与 -0.5e^{-t} 的差 =', np.max(np.abs(x2+0.5*np.exp(-t))))

# --- 2) 三阶线性方程组：已知 2 个特解，用 xi=e3 补基 ---
A = np.diag([-2., -3., -5.])
t0 = 0.3
xi = np.array([0., 0., 1.])
x1 = np.exp(-2*t0)*np.array([1., 0., 0.])
x2v = np.exp(-3*t0)*np.array([0., 1., 0.])
P = np.column_stack([x1, x2v, xi])
eta = np.linalg.solve(P, A@xi)
un = np.exp(eta[2]*t0)
u = np.array([0.0, 0.0, un])   # eta_1=eta_2=0，逐级积分为 0
new_sol = P@u
print('构造的第三解 =', new_sol, ' 方程残差 |A x - x\\prime| =',
      np.linalg.norm(A@new_sol - (-5)*new_sol))

# --- 3) 拟齐次方程首次积分 ---
# dy/dx = x + x^3/y ; F=(2y+x^2)(x^2-y)^2
def F(x, y):
    return (2*y + x*x)*(x*x - y)**2
x0, y0 = 0.5, 0.3
sol = solve_ivp(lambda x, y: [x + x**3/y[0]], [x0, 1.5], [y0], rtol=1e-9, atol=1e-11, dense_output=True)
xs = np.linspace(x0, 1.5, 200)
ys = sol.sol(xs)[0]
Fs = F(xs, ys)
print('拟齐次首次积分漂移 =', abs(Fs[-1]-Fs[0]), ' 相对 =', abs(Fs[-1]-Fs[0])/abs(Fs[0]))

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(t, x2, color='#5470c6', label='降阶构造解')
ax[0].plot(t, np.exp(-t), '--', color='#c23531', label='e^{-t}')
ax[0].legend(fontsize=8); ax[0].set_title('已知一个特解 -> 第二个解')
ax[1].plot(xs, ys, color='#2f9e44')
ax[1].set_xlabel('x'); ax[1].set_ylabel('y'); ax[1].set_title('拟齐次方程数值解')
ax[2].plot(xs, Fs/Fs[0], color='#c23531')
ax[2].set_title('首次积分守恒 (2y+x²)(x²-y)²')
fig.suptitle('已知结构把"求解"降为"积分"')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_02_ode_reduction.png')
fig.savefig(out, dpi=140)
print('已生成', out)
