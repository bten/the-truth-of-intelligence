"""弧度制为何让 sin' = cos、Euler 公式成立，以及微分的线性主部理解。
对应文章：archives/1868, 1815
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

h = 1e-6
# 1) 弧度制：lim sin(x)/x = 1；角度制：= pi/180
x = np.array([1e-2, 1e-3, 1e-4, 1e-5])
rad = np.sin(x)/x
deg = np.sin(x*np.pi/180)/x   # 以“度”为自变量时 sin(x°)/x 的极限 = pi/180
print('弧度 sin(x)/x 溢出 1 的相对误差 =', np.max(np.abs(rad-1)))
print('角度制极限应为 pi/180 =', np.pi/180, ' 数值 =', deg[-1])

# 2) 只有弧度制下 (sin x)'=cos x
xs = np.array([0.3, 1.0, 2.0])
num_der = (np.sin(xs+h)-np.sin(xs-h))/(2*h)
print('弧度制 sin 数值导数 =', num_der)
print('对比 cos x          =', np.cos(xs))
print('角度制导数需乘 pi/180 =', np.cos(xs*np.pi/180)*np.pi/180)

# 3) Euler 公式：e^{i theta} = cos theta + i sin theta
th = np.linspace(0, 2*np.pi, 7)
e = np.exp(1j*th)
print('Euler 公式最大残差 =', np.max(np.abs(e - (np.cos(th)+1j*np.sin(th)))))

# 4) 微分是线性主部：dy = f'(x0) dx，误差是 o(dx)
f = lambda t: t**3 + 2*t
x0 = 1.0
for dx in [0.1, 0.01, 0.001]:
    actual = f(x0+dx)-f(x0)
    linear = (3*x0**2+2)*dx
    print('dx=%.3f  实际增量 %.6e  线性主部 %.6e  误差/dx = %.3e' %
          (dx, actual, linear, abs(actual-linear)/dx))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
t = np.linspace(-0.5, 0.5, 400)
ax.plot(t, np.sin(t)/t, label='弧度 sin(x)/x')
ax.axhline(1, color='r', ls='--', label='极限 1')
ax.set_xlim(-0.5, 0.5); ax.set_ylim(0.9, 1.02); ax.legend(); ax.grid(alpha=.3)
ax.set_title('弧度制的极限（archives/1868）')
ax = axes[1]
dxs = np.logspace(-1, -4, 50)
err = np.array([abs(f(x0+d)-f(x0)-(3*x0**2+2)*d)/d for d in dxs])
ax.loglog(dxs, err, 'o-', label='|余项|/dx → 0')
ax.set_xlabel('dx'); ax.set_ylabel('误差/dx'); ax.legend(); ax.grid(alpha=.3)
ax.set_title('微分是线性主部（archives/1815）')
fig.tight_layout(); fig.savefig('fig_00_02_radian_differential.png', dpi=120)
print('图片已保存 fig_00_02_radian_differential.png')
