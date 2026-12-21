# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：封闭曲线面积的行列式变换法（不用 Green 公式）
复现科学空间《封闭曲线所围成的面积：一个新技巧》(archives/3441)：
把区域参数化为 (x,y)=(s f(t), s g(t)), s∈[0,1]，雅可比行列式给出
  Area = ∫∫ |∂(x,y)/∂(s,t)| ds dt = (1/2)∮(x dy - y dx)。
数值验证三种算法一致：行列式变换 / 格林公式 / 多边形鞋带公式。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3441)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 椭圆参数 f(t)=a cos t, g(t)=b sin t, 理论面积 πab
a, b = 3.0, 1.5
theory = np.pi*a*b
N = 2000
t = np.linspace(0, 2*np.pi, N, endpoint=False)
dt = 2*np.pi/N
f, g = a*np.cos(t), b*np.sin(t)
fp, gp = -a*np.sin(t), b*np.cos(t)

# 方法1：格林公式 1/2 ∮(x dy - y dx)
area_green = 0.5*np.sum(f*gp - g*fp)*dt

# 方法2：鞋带公式（离散多边形）
area_shoelace = 0.5*np.abs(np.sum(f*np.roll(g, -1) - np.roll(f, -1)*g))

# 方法3：行列式变换法，在 (s,t) 网格上直接积分 |∂(x,y)/∂(s,t)|
# ∂x/∂s=f, ∂x/∂t=s f'; ∂y/∂s=g, ∂y/∂t=s g'  => det = s(f g' - g f')
Ns = 300
ss = np.linspace(0, 1, Ns, endpoint=False)
ds = 1.0/Ns
det_sum = 0.0
for s in ss:
    det = s*(f*gp - g*fp)
    det_sum += np.abs(det).sum()*dt
area_jac = det_sum*ds

print("=" * 60)
print("椭圆 a=%.1f, b=%.1f 理论面积 πab = %.6f" % (a, b, theory))
for name, val in [('行列式变换法', area_jac), ('格林公式法', area_green), ('鞋带公式法', area_shoelace)]:
    print("  %-8s = %.6f  相对误差 = %.2e" % (name, val, abs(val-theory)/theory))

# 可视化：径向收缩参数化网格 (s,t) 的雅可比
fig = plt.figure(figsize=(12, 3.8))
ax1 = fig.add_subplot(1, 3, 1)
ts = np.linspace(0, 2*np.pi, 200)
for s in np.linspace(0.2, 1, 6):
    ax1.plot(s*a*np.cos(ts), s*b*np.sin(ts), lw=1)
ax1.set_aspect('equal'); ax1.set_title(r'径向收缩参数化 $(sf(t),sg(t))$')

ax2 = fig.add_subplot(1, 3, 2)
ax2.plot(t, f*gp - g*fp, 'b-', lw=1.5)
ax2.axhline(0, color='k', lw=0.5); ax2.set_title(r'被积函数 $f g\prime-g f\prime=a b$')

ax3 = fig.add_subplot(1, 3, 3)
names = ['理论', '行列式', '格林', '鞋带']
vals = [theory, area_jac, area_green, area_shoelace]
ax3.bar(names, vals, color=['k', 'tab:blue', 'tab:orange', 'tab:green'])
ax3.set_title('四种途径面积一致')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_02_area_jacobian.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
