# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：反演几何与三个相切圆的公切圆
复现 archives/2320、2333：以切点为反演中心，两个相切圆变成两条平行线，
公切圆变成同时与两平行线相切的圆；同时用笛卡尔圆定理给出四边形半径。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 三个两两相切的单位圆：圆心置于边长 2 的正三角形顶点
centers = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, np.sqrt(3)]])
r = 1.0

# 笛卡尔圆定理：k4 = k1+k2+k3 ± 2 sqrt(k1 k2 + k2 k3 + k3 k1)
ks = np.array([1/r, 1/r, 1/r])
k_inner = ks.sum() + 2*np.sqrt(ks[0]*ks[1] + ks[1]*ks[2] + ks[2]*ks[0])
r_inner = 1/k_inner
k_outer = ks.sum() - 2*np.sqrt(ks[0]*ks[1] + ks[1]*ks[2] + ks[2]*ks[0])
r_outer = 1/abs(k_outer)
centroid = centers.mean(axis=0)
dists = np.linalg.norm(centers - centroid, axis=1)
print(' Descartes 内切圆半径 =', r_inner, ' 外切圆半径 =', r_outer)
print(' 内切圆圆心到三圆心距离 =', dists, ' 理论 =', r + r_inner)
print(' 相切残差 =', np.max(np.abs(dists - (r + r_inner))))

# 反演 w = 1/conj(z)，以圆0与圆1的切点 (1,0) 为反演中心
# 圆 (x-c)^2+y^2=c^2（平移后过原点）映为直线 Re(w)=1/(2c)
c_shift = np.array([-1.0, 1.0])   # 两圆心相对切点的横坐标
lines = 1/(2*c_shift)
print(' 反演后两条平行线 x =', lines)
print(' 反演平面中同时与两平行线相切的圆半径 =', abs(lines[1]-lines[0])/2,
      '（反演回去即所求公切圆；原平面 Descartes 半径 =', r_inner, '）')

# 布图
t = np.linspace(0, 2*np.pi, 300)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for (cx, cy) in centers:
    ax[0].plot(cx + r*np.cos(t), cy + r*np.sin(t), color='#5470c6')
    ax[0].scatter([cx], [cy], s=14, color='#5470c6')
ax[0].plot(centroid[0] + r_inner*np.cos(t), centroid[1] + r_inner*np.sin(t), color='#c23531', lw=2,
           label='Descartes 内切圆')
# 外切圆（圆心同 centroid，半径 1/k_outer，取负曲率表示包围三圆）
ax[0].plot(centroid[0] + r_outer*np.cos(t), centroid[1] + r_outer*np.sin(t), '--', color='#91cc75',
           label='外接圆')
ax[0].set_aspect('equal'); ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)
ax[0].set_title('三相切圆与公切圆')

# 反演示意：以原点为反演中心，两个过原点的圆 -> 两条平行线
fig_c = np.array([[1.0, 0.0], [-1.0, 0.0]])   # 圆心 (±1,0)，半径 1，均过原点
for (cx, cy) in fig_c:
    ax[1].plot(cx + np.cos(t), cy + np.sin(t), color='#5470c6')
ax[1].axvline(0.5, color='#c23531', ls='--', label='反演像：x=1/2')
ax[1].axvline(-0.5, color='#91cc75', ls='--', label='反演像：x=-1/2')
ax[1].set_aspect('equal'); ax[1].set_xlim(-2.2, 2.2); ax[1].set_ylim(-2.2, 2.2)
ax[1].legend(fontsize=9); ax[1].grid(alpha=.3)
ax[1].set_title('过反演中心的圆 → 平行线')

fig.suptitle('反演把"公切圆"难题化为"与平行线相切的圆"')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_02_inversion_circles.png')
fig.savefig(out, dpi=140)
print('已生成', out)
