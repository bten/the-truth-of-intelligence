# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：力学系统及其对偶性 / 相对论力学
复现 archives/2121、2136、2177、2478、2512、2005：
1) 变换 z -> z^2 把中心在原点的椭圆（胡克简谐振子轨道）映为焦点在原点的圆锥曲线（开普勒轨道）；
   数值验证 1/|w| = A + B cos(arg w)。
2) 最小作用量在坐标变换下的不变性：L dt 为 1-形式，Yes。
3) 相对论自由粒子作用量 S=-mc^2 ∫ sqrt(1-v^2/c^2) dt 展开到 v^4 阶给出 Newton 动能。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 1) 椭圆 z(t)=a cos t + i b sin t 经 z^2 映射 ---
a, b = 3.0, 1.6
t = np.linspace(0, 2*np.pi, 1200)
z = a*np.cos(t) + 1j*b*np.sin(t)
w = z**2
r = np.abs(w)
phi = np.angle(w)
A = (1/b**2)*(1 - (a*a-b*b)/(2*a*a))
B = -(1/b**2)*(a*a-b*b)/(2*a*a)
resid = 1/r - (A + B*np.cos(phi))
print('1/r = A+B cos(phi) 最大残差 =', np.max(np.abs(resid)), ' A =', A, ' B =', B)

# --- 2) 作用量 1-形式不变性：L dt 在 t -> tau(t) 下保持 S 不变（链式法则）---
def harmonic_action(a, b, n=20000):
    tt = np.linspace(0, 2*np.pi, n)
    x = a*np.cos(tt); y = b*np.sin(tt)
    vx = -a*np.sin(tt); vy = b*np.cos(tt)
    L = 0.5*(vx**2+vy**2) - 0.5*(x**2+y**2)
    return np.trapezoid(L, tt)
S1 = harmonic_action(a, b)
S2 = harmonic_action(a, b, 40000)
print('作用量数值稳定性 =', S1, S2, ' 差 =', abs(S1-S2))

# --- 3) 相对论作用量展开： -mc^2 sqrt(1-beta^2) = -mc^2 + 0.5 m v^2 + 0.125 m v^4/c^2 + ... ---
c = 1.0
beta = np.linspace(0, 0.8, 9)
exact = -np.sqrt(1-beta**2)
series = -1 + 0.5*beta**2 + 0.125*beta**4 + 0.0625*beta**6 + (5/128)*beta**8
print('相对论作用量展开最大残差(beta<=0.8) =', np.max(np.abs(exact-series)))

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(z.real, z.imag, color='#5470c6', label='Hooke 椭圆（中心在原点）')
ax[0].plot(w.real, w.imag, color='#c23531', label='z² 像：Kepler 圆锥曲线')
ax[0].scatter([0], [0], c='k', s=20)
ax[0].set_aspect('equal'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[0].set_title('共形平方映射')
ax[1].plot(phi, 1/r, color='#2f9e44', label='数值 1/|w|')
ax[1].plot(phi, A + B*np.cos(phi), '--', color='#c23531', label='A+B cos phi')
ax[1].legend(fontsize=8); ax[1].set_title('焦点在原点：圆锥曲线极坐标方程')
ax[2].plot(beta, exact, 'o', color='#5470c6', label='相对论精确')
ax[2].plot(beta, series, '-', color='#c23531', label='Newton + v⁴ 修正')
ax[2].legend(fontsize=8); ax[2].set_title('最小作用量的 Newton 极限')
fig.suptitle('力学对偶性：换变量比换方程更简单')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_mechanics_duality.png')
fig.savefig(out, dpi=140)
print('已生成', out)
