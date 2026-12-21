"""洛伦兹变换的矩阵推导、不变量与相对论时空效应。
对应文章：archives/1889, 1923, 1971, 1749, 1744
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

c = 1.0

def boost(beta):
    g = 1/np.sqrt(1-beta**2)
    # 用 ct, x 坐标的 2x2 矩阵（对称形式）
    return np.array([[g, -g*beta], [-g*beta, g]])

betas = [0.2, 0.6, 0.9]
print('洛伦兹 boost 矩阵与间隔不变性:')
for b in betas:
    L = boost(b)
    v = np.array([5.0, 2.0])  # (ct, x)
    vp = L @ v
    inv = v[0]**2 - v[1]**2
    invp = vp[0]**2 - vp[1]**2
    print('  beta=%.1f  det(L)=%.6f  间隔残差=%.3e' % (b, np.linalg.det(L), abs(inv-invp)))

# 速度合成：u' = (u-v)/(1-uv/c^2)
def compose(u, v):
    return (u - v)/(1 - u*v)

print('速度合成：u=0.9,v=0.6 ->', compose(0.9, 0.6), '（应 <1）')
print('光速不变：u=1,v=0.6 ->', compose(1.0, 0.6))

# 长度收缩与时间延缓
for b in betas:
    g = 1/np.sqrt(1-b**2)
    print('beta=%.1f  长度收缩因子 1/gamma=%.4f  时间延缓因子 gamma=%.4f' % (b, 1/g, g))

# 双曲参数化：boost = 双曲旋转，快度 phi = artanh(beta)
phi = 0.8
b = np.tanh(phi)
L = boost(b)
Lhyp = np.array([[np.cosh(phi), -np.sinh(phi)], [-np.sinh(phi), np.cosh(phi)]])
print('快参数化矩阵与 boost 最大差 =', np.max(np.abs(L-Lhyp)))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
bs = np.linspace(0, 0.99, 200)
gam = 1/np.sqrt(1-bs**2)
ax.plot(bs, gam, label='γ 时间延缓')
ax.plot(bs, 1/gam, label='1/γ 长度收缩')
ax.set_xlabel('beta=v/c'); ax.legend(); ax.grid(alpha=.3)
ax.set_title('长度收缩与时间延缓（1971）')
ax = axes[1]
# Minkowski 图：boost 保持双曲线 ct^2-x^2=const
th = np.linspace(-2, 2, 200)
for k in [1, 2]:
    ax.plot(k*np.cosh(th), k*np.sinh(th), alpha=.6, label='间隔=%d' % (k*k))
b = 0.6; L = boost(b)
for k in [1, 2]:
    pts = np.array([k*np.cosh(th), k*np.sinh(th)])
    tp = L @ pts
    ax.plot(tp[0], tp[1], '--', alpha=.8)
ax.set_xlim(0, 10); ax.set_ylim(-8, 8); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title('boost = 双曲旋转（1889/1923）')
fig.tight_layout(); fig.savefig('fig_00_06_lorentz_matrix.png', dpi=120)
print('图片已保存 fig_00_06_lorentz_matrix.png')
