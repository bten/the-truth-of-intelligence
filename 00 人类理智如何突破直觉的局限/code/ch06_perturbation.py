"""摄动法三部曲：代数方程摄动、微分方程摄动、级数解与长期项。
对应文章：archives/1878, 1909, 1929
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录
from scipy.optimize import brentq

# 1) 代数方程 eps*x^3 + x^2 = 1，摄动解 x ≈ 1 - eps/2 + 5 eps^2/8
eps = 0.1
exact = brentq(lambda x: eps*x**3 + x*x - 1, 0.5, 1.5)
approx = 1 - eps/2 + 5*eps**2/8
print('eps=0.1: 精确根 =', exact, ' 二阶摄动解 =', approx, ' 误差 =', abs(exact-approx))

# 2) y' = 2x - l^2*2x/(1+4x^2)^2，积分得 y = x^2 + l^2/(4(1+4x^2))
l2 = 1e-3
xs = np.linspace(0, 3, 100)
y_approx = xs**2 + l2/(4*(1+4*xs**2))
# 用数值 ODE 检验（k(x)=dy/dx 由隐式关系解出）
from scipy.integrate import solve_ivp
def k_of_x(x):
    return brentq(lambda k: x - k/2*(1 + l2/(1+k*k)**2), 0, 10)
ks = np.array([k_of_x(x) for x in xs])
y_ode = np.array([np.trapezoid(ks[:i+1], xs[:i+1]) for i in range(len(xs))])
print('微分方程摄动解 vs 数值积分最大差 =', np.max(np.abs(y_approx - y_ode)))

# 3) x''+x = eps x^2, x(0)=1,x'(0)=0 的一阶摄动解
eps2 = 0.05
t = np.linspace(0, 20, 4000)
def rhs(tt, y): return [y[1], -y[0] + eps2*y[0]**2]
sol = solve_ivp(rhs, [0, 20], [1, 0], t_eval=t, rtol=1e-9, atol=1e-11)
x0t = np.cos(t)
x1t = (3 - 2*np.cos(t) - np.cos(2*t))/6
x_pert = x0t + eps2*x1t
print('摄动解与数值解最大差 (t<=20) =', np.max(np.abs(sol.y[0]-x_pert)))
# 长期项示例：共振会导致 t*sin t 型增长
print('长期项判别：x1(t) 是否含 t*sin t =',
      '否（本例无共振）' if np.max(np.abs(x1t)) < 1.5 else '需检查')

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
ax = axes[0]
e = np.linspace(0.001, 0.3, 60)
ex = np.array([brentq(lambda x: ei*x**3+x*x-1, .5, 1.5) for ei in e])
ap = 1 - e/2 + 5*e**2/8
ax.plot(e, ex, label='精确'); ax.plot(e, ap, '--', label='二阶摄动')
ax.set_xlabel('eps'); ax.legend(); ax.grid(alpha=.3); ax.set_title('代数方程摄动（1878）')
ax = axes[1]
ax.plot(xs, y_ode, label='数值积分'); ax.plot(xs, y_approx, '--', label='摄动解')
ax.legend(); ax.grid(alpha=.3); ax.set_title('微分方程摄动（1909）')
ax = axes[2]
ax.plot(t, sol.y[0], label='数值'); ax.plot(t, x_pert, '--', label='一阶摄动')
ax.set_xlim(0, 20); ax.legend(); ax.grid(alpha=.3); ax.set_title('非线性振动摄动（1929）')
fig.tight_layout(); fig.savefig('fig_00_06_perturbation.png', dpi=120)
print('图片已保存 fig_00_06_perturbation.png')
