# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：为什么需要场——从相对论推出磁
复现 archives/1999、2004、1987：
1) 洛伦兹变换保持时空间隔 ds^2 = c^2 dt^2 - dx^2 不变；
2) 电磁场在洛伦兹 boost 下混合：运动电荷的电场变换产生磁场，B ~ v/c^2 × E；
3) 两条平行电流间的磁力/电力 ≈ v^2/c^2，v=1mm/s 时依然"可测但极小"，说明磁是低速相对论效应。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

c = 299792458.0
betas = np.linspace(0, 0.95, 300)
gammas = 1/np.sqrt(1-betas**2)

# --- 1) 时空间隔不变性 ---
dt, dx = 1.0, 0.6
bs = np.linspace(0, 0.9, 200)
gs = 1/np.sqrt(1-bs**2)
dt_p = gs*(dt - bs*dx)
dx_p = gs*(dx - bs*dt)
s0 = dt**2 - dx**2
s1 = dt_p**2 - dx_p**2
print('间隔不变性最大残差 =', np.max(np.abs(s1-s0)))

# --- 2) 场变换：纯电场 E_y 在沿 x 方向 boost 下产生 B_z = -gamma v E_y/c^2 ---
Ey = 1.0
for beta in [0.1, 0.5, 0.9]:
    gamma = 1/np.sqrt(1-beta**2)
    Bz = -gamma*beta*Ey/c
    print('beta=%.1f  Bz/Ey = %.4e' % (beta, Bz/Ey))

# --- 3) 平行电流：F_m/F_e = v^2/c^2 ---
vs = np.array([1e-3, 1e2, 1e5, 1e7, 0.1*c])
ratios = (vs/c)**2
print('v=1mm/s 时磁力/电力 =', ratios[0])

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(bs, s1, color='#5470c6', label='boost 后')
ax[0].axhline(s0, color='#c23531', ls='--', label='原间隔')
ax[0].set_title('洛伦兹变换保持时空间隔'); ax[0].legend(fontsize=8)
ax[1].plot(betas, gammas, color='#2f9e44')
ax[1].set_xlabel('v/c'); ax[1].set_ylabel('gamma')
ax[1].set_title('相对论因子在低速近乎为 1')
ax[2].loglog(vs, ratios, 'o-', color='#c23531')
ax[2].set_xlabel('漂移速度 v (m/s)'); ax[2].set_ylabel('F_m / F_e')
ax[2].axvline(1e-3, color='k', ls=':')
ax[2].set_title('磁 = 低速下的相对论修正')
fig.suptitle('场的必要性：局域场论取代超距作用，磁是电的相对论面相')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_field_relativity.png')
fig.savefig(out, dpi=140)
print('已生成', out)
