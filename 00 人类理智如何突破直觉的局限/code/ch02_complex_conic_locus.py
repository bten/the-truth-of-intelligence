"""复数化简二次曲线、椭圆定长弦中点轨迹、旋转双曲线最短距离。
对应文章：archives/1851, 1898, 1904
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

# 1) 用复数化简 Ax^2+2Bxy+Cy^2=1
# 代入 z=x+yi 得 (A-C-2iB) z^2 + (A-C+2iB) zbar^2 + 2(A+C) z zbar = 4
# 令 Z=sqrt(A-C-2iB) z，则 (1+s)X^2 + (s-1)Y^2 = 2，s=(A+C)/|A-C-2iB|
A, B, C = 3.0, 1.0, 1.0
alpha = (A - C) - 2j * B
w = np.sqrt(alpha)
s = (A + C) / abs(alpha)
# 对椭圆 A x^2 + 2B x y + C y^2 = 1 上的点验证化简前后等价
theta = np.linspace(0, 2*np.pi, 12)
errs = []
for th in theta:
    x = 0.5*np.cos(th)
    disc = (2*B*x)**2 - 4*C*(A*x*x - 1)
    if disc < 0:
        continue
    y = (-2*B*x + np.sqrt(disc))/(2*C)
    z = x + 1j*y
    Z = z * w
    lhs = A*x*x + 2*B*x*y + C*y*y                    # 应为 1
    rhs = ((1+s)*Z.real**2 + (s-1)*Z.imag**2)/2      # 应为 1
    errs.append(abs(lhs - rhs))
print('复数化简二次型最大残差 =', max(errs) if errs else 'N/A')

# 2) 椭圆定长弦中点轨迹：对一组 (t1,t2) 参数求中点，代入隐式方程
a, b, r = 3.0, 2.0, 1.5   # 半长轴、半短轴、半弦长
def locus_implicit(x, y):
    return (x*x/a**2 + y*y/b**2 - 1) * (x*x/a**4 + y*y/b**4 + r*r/(a**2*b**2)) + r*r/(a**2*b**2)

# 数值求满足 |AB|=2r 的端点对与其中点
from scipy.optimize import brentq
mids = []
for t1 in np.linspace(0, 2*np.pi, 15)[:-1]:
    A1 = np.array([a*np.cos(t1), b*np.sin(t1)])
    def chord(t2):
        B1 = np.array([a*np.cos(t2), b*np.sin(t2)])
        return np.linalg.norm(A1-B1) - 2*r
    # 在 (t1, t1+pi) 之间找根
    try:
        t2 = brentq(chord, t1+0.05, t1+np.pi-0.05)
    except Exception:
        continue
    B1 = np.array([a*np.cos(t2), b*np.sin(t2)])
    mids.append((A1+B1)/2)
res = [(m, locus_implicit(*m)) for m in mids]
print('椭圆定长弦中点轨迹样本数 =', len(res))
for m, rv in res[:5]:
    print('  中点 (%.3f, %.3f)  隐式方程残差 %.3e' % (m[0], m[1], rv))
if res:
    print('轨迹方程最大残差 =', max(abs(rv) for _, rv in res))

# 3) 旋转双曲线 y = sqrt(3) x - 1/x 的最短距离
k = np.sqrt(3) - 2
xx = np.sqrt(2)/2
yy = np.sqrt(3)*xx - 1/xx
dist = 2*np.hypot(xx, yy)
print('最短距离数值 =', dist, ' 理论 2(sqrt(3)-1) =', 2*(np.sqrt(3)-1),
      ' 差 =', abs(dist - 2*(np.sqrt(3)-1)))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
t = np.linspace(-3, 3, 500); ax.plot(t, np.sqrt(3)*t - 1/t, label='旋转双曲线')
ax.plot(t, np.sqrt(3)*t, '--', alpha=.5, label='渐近线')
ax.plot(t, k*t, ':', alpha=.7, label='角平分线')
ax.set_xlim(-3, 3); ax.set_ylim(-8, 8); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title('旋转双曲线与渐近线（archives/1904）')
ax = axes[1]
tt = np.linspace(0, 2*np.pi, 600)
X = np.linspace(-a, a, 400); Y = np.linspace(-b, b, 400)
XX, YY = np.meshgrid(X, Y)
ax.contour(XX, YY, locus_implicit(XX, YY), levels=[0], colors=['#1f77b4'])
ax.plot(a*np.cos(tt), b*np.sin(tt), '--', alpha=.5, color='gray', label='原椭圆')
if res:
    M = np.array([m for m, _ in res]); ax.plot(M[:,0], M[:,1], 'ro', ms=4)
ax.set_aspect('equal'); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title('椭圆定长弦中点轨迹（archives/1898）')
fig.tight_layout(); fig.savefig('fig_00_02_complex_conic_locus.png', dpi=120)
print('图片已保存 fig_00_02_complex_conic_locus.png')
