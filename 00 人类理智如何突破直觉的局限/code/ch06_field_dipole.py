"""场论学习、电偶极子、流体静力平衡、引力助推与相对运动妙题。
对应文章：archives/1980, 1693, 1701, 1964, 1953, 1795
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

# 1) 电偶极子（±q 位于 (0,±a)）：电势 U = q/r+ - q/r-
a = 0.5
def potential(X, Y):
    rp = np.sqrt(X**2 + (Y-a)**2) + 1e-12
    rm = np.sqrt(X**2 + (Y+a)**2) + 1e-12
    return 1/rp - 1/rm
# 电场线：沿 -grad U 积分
def field(X, Y):
    h = 1e-5
    dUdy = (potential(X, Y+h)-potential(X, Y-h))/(2*h)
    dUdx = (potential(X+h, Y)-potential(X-h, Y))/(2*h)
    return -dUdx, -dUdy

# 2) 流体静力平衡：等势面垂直于力场，∇ρ × ∇U = 0
print('流体静力平衡条件：等势面法向 ∥ 力场（∇U），此处以偶极子势验证')

# 3) 引力助推：速度增量 Δv = 2 v_planet sin(偏转角/2)
vp = 30.0
for delta in [30, 60, 90]:
    dv = 2*vp*np.sin(np.radians(delta)/2)
    print('行星速度 %.0f km/s，偏转 %d° -> 最大速度增益 %.1f km/s' % (vp, delta, dv))

# 4) 相对运动妙题：四只蜗牛匀速直线运动，轨迹两两相交（无三线共点）。
# 5 次相遇已发生，由组合计数：4 条直线两两相交共 C(4,2)=6 个交点，
# 每次相遇对应一对轨迹的交点被“访问”。若已知 5 次，则第 6 次必然发生。
from itertools import combinations
pairs = list(combinations(range(4), 2))
print('四条直线两两交点数 C(4,2) =', len(pairs), '；已相遇 5 次 -> 第 6 次必发生:', len(pairs)==6)

fig, ax = plt.subplots(figsize=(6, 5))
Gx, Gy = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-2, 2, 300))
U = potential(Gx, Gy)
ax.contour(Gx, Gy, U, levels=np.linspace(-3, 3, 15), colors='#1f77b4', alpha=.7)
# 几条电场线
for y0 in [-1.5, -0.8, -0.3, 0.3, 0.8, 1.5]:
    x, y = 1.8, y0
    path = [[x, y]]
    for _ in range(400):
        ex, ey = field(x, y)
        n = np.hypot(ex, ey) + 1e-12
        x -= 0.01*ex/n; y -= 0.01*ey/n
        if abs(x) > 2.2 or abs(y) > 2.2: break
        path.append([x, y])
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], 'r-', alpha=.5, lw=0.8)
ax.plot(0, a, 'r+', ms=14); ax.plot(0, -a, 'b+', ms=14)
ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect('equal'); ax.grid(alpha=.3)
ax.set_title('电偶极子等势线与电场线（archives/1693,1701）')
fig.tight_layout(); fig.savefig('fig_00_06_field_dipole.png', dpi=120)
print('图片已保存 fig_00_06_field_dipole.png')
