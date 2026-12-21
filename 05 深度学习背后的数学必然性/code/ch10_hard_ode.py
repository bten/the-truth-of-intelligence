# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（十二）：“硬刚”扩散ODE
参考：https://spaces.ac.cn/archives/9280
  - 由雅可比行列式 + 一阶泰勒直接得到连续性方程，无需 SDE/FP 过渡；
  - 取 f = -D_t ∇log p_t 后方程变成扩散方程，D_t 为常数时是热传导方程；
  - 解为高斯混合 p_t = ∫N(x;x0,σ_t^2)p0，速度场 f = (x-E[x0|x_t])/t。
运行：python ch10_hard_ode.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(3)
MU = np.array([-2.0, 2.0])


def p_t(x, t):
    v = np.maximum(t, 1e-4) ** 2
    return 0.5 * (np.exp(-0.5 * (x - MU[0]) ** 2 / v)
                  + np.exp(-0.5 * (x - MU[1]) ** 2 / v)) / np.sqrt(2 * np.pi * v)


def post_mean(x, t):
    v = t ** 2
    lp = -0.5 * (x[None, :] - MU[:, None]) ** 2 / v
    lp = lp - lp.max(axis=0)
    w = np.exp(lp)
    w /= w.sum(axis=0)
    return w[0] * MU[0] + w[1] * MU[1]


def velocity(x, t):
    return (x - post_mean(x, t)) / t


# 1) 热传导方程残差：∂t p = t ∂xx p
xs = np.linspace(-5, 5, 2001)
t0, dt, dx = 1.0, 1e-4, xs[1] - xs[0]
p = p_t(xs, t0)
dpdt = (p_t(xs, t0 + dt) - p_t(xs, t0 - dt)) / (2 * dt)
d2p = (p_t(xs + dx, t0) - 2 * p + p_t(xs - dx, t0)) / dx ** 2
print('热传导方程最大归一化残差: %.2e'
      % (np.max(np.abs(dpdt - t0 * d2p)) / np.max(np.abs(dpdt))))

# 2) 对数密度恒等式：∂t log p = -∇·f - f·∇log p
res = []
for t in (0.4, 0.7, 1.0, 1.4):
    p = p_t(xs, t)
    mask = p > 1e-8
    dlp_dt = (np.log(p_t(xs, t + dt)) - np.log(p_t(xs, t - dt))) / (2 * dt)
    f = velocity(xs, t)
    df = (velocity(xs + dx, t) - velocity(xs - dx, t)) / (2 * dx)
    dlp_dx = (np.log(np.maximum(p_t(xs + dx, t), 1e-300))
              - np.log(np.maximum(p_t(xs - dx, t), 1e-300))) / (2 * dx)
    lhs, rhs = dlp_dt[mask], (-df - f * dlp_dx)[mask]
    res.append(np.max(np.abs(lhs - rhs)) / np.max(np.abs(lhs)))
print('对数密度恒等式最大相对残差: %.2e' % max(res))

# 3) 反向积分：x_T ~ N(0,T^2) 走回 p0
T = 3.0
n = 4000
xT = T * rng.normal(size=n)
ts = np.linspace(T, 0.02, 1200)
x = xT.copy()
for i in range(len(ts) - 1):
    t, h = ts[i], ts[i + 1] - ts[i]
    k1 = velocity(x, t)
    k2 = velocity(x + 0.5 * h * k1, t + 0.5 * h)
    k3 = velocity(x + 0.5 * h * k2, t + 0.5 * h)
    k4 = velocity(x + h * k3, t + h)
    x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
frac = np.mean(x < 0)
dist = np.minimum(np.abs(x - MU[0]), np.abs(x - MU[1]))
print('生成分布：均值 %.4f（理论 0），标准差 %.4f（理论 2.0000）'
      % (x.mean(), x.std()))
print('负模态比例 %.4f（理论 0.5），到最近原子的平均距离 %.4f' % (frac, np.mean(dist)))

# 4) p_T 与 N(0,T^2) 的总变差
print('=== p_T 与 N(0,T^2) 的总变差 ===')
for T2 in (1.0, 2.0, 4.0, 8.0):
    g = np.exp(-0.5 * xs ** 2 / T2 ** 2) / (np.sqrt(2 * np.pi) * T2)
    tv = 0.5 * np.sum(np.abs(p_t(xs, T2) - g)) * dx
    print('  T=%.0f TV=%.4f' % (T2, tv))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for t in (0.3, 0.7, 1.5, 3.0):
    axes[0].plot(xs, p_t(xs, t), label='t=%.1f' % t)
axes[0].set_xlim(-6, 6); axes[0].legend(fontsize=8)
axes[0].set_xlabel('$x$'); axes[0].set_ylabel('$p_t(x)$')
axes[0].set_title('(a) 热传导方程的解')
axes[0].grid(alpha=0.3)
axes[1].hist(x, bins=60, density=True, alpha=0.6, label='ODE 生成')
axes[1].plot(xs, p_t(xs, 0.03), 'r-', lw=1.5, label='$p_0$ 近似')
axes[1].set_xlim(-4, 4); axes[1].legend(fontsize=8)
axes[1].set_xlabel('$x$'); axes[1].set_title('(b) 反推回 t≈0')
plt.tight_layout()
plt.savefig('fig_05_10_hard_ode.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_hard_ode.png')
