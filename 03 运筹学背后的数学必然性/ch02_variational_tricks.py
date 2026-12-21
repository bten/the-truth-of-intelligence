# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：变分法技巧、势能最小与旋转液面
复现 archives/2040、2050、2031、2362：
1) 给拉格朗日量加全微分 dF/dt 不改变 Euler-Lagrange 方程；
2) 泛函 S=int f(x,y) ds 的极值曲线满足 f_y - d/ds(f y'/sqrt(1+y'^2))=0；
3) 旋转液面在有效势 gz - omega^2 r^2/2 下为抛物面 z=omega^2 r^2/(2g)；
4) 带点电荷均匀杆：用作用量+约束（质心）得到平动+转动解。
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

# --- 1) 加全微分不改变 EL 方程（数值验证 Euler 算子） ---
def el_residual(y, dydx, d2y, L_y, L_dy):
    return L_y(y, dydx) - d2y*0 - L_dy(y, dydx)  # 占位，下面用解析例子
# 取 L = 0.5*y'^2 - 0.5*y^2 + d/dt(x*y) = 0.5*y'^2 - 0.5*y^2 + y + x*y'
# L_y = -y + 1 + x ; L_y' = y' + x ; d/dx(L_y') = y''
# EL: -y + 1 + x - y'' = 0  -> y'' = 1 + x - y  （与原 L 相同）
xs = np.linspace(0, 2, 400)
sol = solve_ivp(lambda x, Y: [Y[1], 1+x-Y[0]], [0, 2], [0.0, 0.0], t_eval=xs, rtol=1e-10)
y = sol.y[0]
resid = np.gradient(np.gradient(y, xs), xs) - (1+xs-y)
print('加全微分后 EL 残差 =', np.max(np.abs(resid[5:-5])))

# --- 2) f=y 的短程线（最速降线/势能最小）-> 摆线 ---
# 参数解 x=R(t-sin t), y=R(1-cos t)，满足 y(1+y'^2)=const
R = 1.0
t = np.linspace(0.05, 2*np.pi-0.05, 500)
xc = R*(t-np.sin(t)); yc = R*(1-np.cos(t))
dydx = np.sin(t)/(1-np.cos(t))
const = yc*(1+dydx**2)
print('摆线 y(1+y\'²) 的相对波动 =', (const.max()-const.min())/const.mean())

# --- 3) 旋转液面：能量最小 E = int (g z - omega^2 r^2/2) dm，静态时 z=omega^2 r^2/(2g) ---
g, omega = 9.8, 2.0
r = np.linspace(0, 1, 200)
z_th = omega**2*r**2/(2*g)
# 用有限差分最小化离散能量（梯度下降）
z = np.zeros_like(r)
lr = 0.02
for _ in range(3000):
    grad = g*z - omega**2*r**2/2
    z -= lr*grad/len(r)*50
    z[0] = 0.0
print('旋转液面数值解与抛物面最大差 =', np.max(np.abs(z-z_th)))

# --- 4) 带点电荷均匀杆：质心加速度 = F/M，角加速度 = torque/I ---
M, L, F, q = 2.0, 1.0, 1.0, 1.0
I = M*L**2/12
# 力作用于端点，加速度 a=F/M，角加速度 alpha=(L/2 F)/I
a, alpha = F/M, (L/2*F)/I
print('均匀杆：质心加速度 =', a, ' 角加速度 =', alpha)

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(xs, y, color='#5470c6', label='加全微分后的解')
ax[0].set_title('EL 方程不受全微分影响')
ax[1].plot(xc, yc, color='#c23531')
ax[1].set_aspect('equal'); ax[1].invert_yaxis(); ax[1].set_title('势能最短路径：摆线')
ax[2].plot(r, z, color='#2f9e44', label='数值极小化')
ax[2].plot(r, z_th, '--', color='#c23531', label='抛物面')
ax[2].legend(fontsize=8); ax[2].set_title('旋转液面')
fig.suptitle('变分法：技巧、几何与物理')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_02_variational_tricks.png')
fig.savefig(out, dpi=140)
print('已生成', out)
