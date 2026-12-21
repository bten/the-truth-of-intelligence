"""Dirac δ 函数：从均匀细杆密度极限到冲激的筛选性质。
对应文章：archives/1870
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

# 1) 均匀细杆质量 1、长度 2l，密度 1/(2l)；令 l->0 得 δ(x)
def rho(x, l):
    return np.where(np.abs(x) <= l, 1/(2*l), 0.0)

xs = np.linspace(-1, 1, 20001)
for l in [0.2, 0.05, 0.01]:
    m = np.trapezoid(rho(xs, l), xs)
    print('l=%.2f  总质量 = %.6f（应为 1）' % (l, m))

# 2) 筛选性质 ∫ δ(x) f(x) dx = f(0)：用窄矩形近似
f = lambda x: np.cos(x) + 2*x**2
l = 1e-4
mask = np.abs(xs) <= l
integral = np.trapezoid(rho(xs, l)[mask] * f(xs[mask]), xs[mask])
print('∫δ(x)f(x)dx 近似 =', integral, ' f(0) =', f(0), ' 差 =', abs(integral-f(0)))

# 3) δ 的傅里叶表示 δ(x) = (1/2π)∫ e^{ikx} dk，用有限带宽截断
kmax = 2000
k = np.linspace(-kmax, kmax, 200001)
x0 = 0.3
d_approx = np.trapezoid(np.exp(1j*k*x0), k)/(2*np.pi)
print('δ(0.3) 截断傅里叶近似（实部）=', d_approx.real, '（x0≠0 应趋于 0）')

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
for l in [0.2, 0.05, 0.01]:
    ax.plot(xs, rho(xs, l), label='l=%.2f' % l)
ax.set_xlim(-0.5, 0.5); ax.set_ylim(0, 55); ax.legend(); ax.grid(alpha=.3)
ax.set_title('细杆密度极限 → δ（archives/1870）')
ax = axes[1]
kx = np.linspace(-np.pi, np.pi, 2000)
sinc = np.sin(kmax*kx/2)/(np.pi*kx/2)
ax.plot(kx, sinc.real if np.iscomplexobj(sinc) else sinc)
ax.set_title('δ 的 Dirac 核（截断）'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig('fig_00_04_dirac_delta.png', dpi=120)
print('图片已保存 fig_00_04_dirac_delta.png')
