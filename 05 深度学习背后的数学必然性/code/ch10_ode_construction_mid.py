# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（十五）：构建ODE的一般步骤（中）
参考：https://spaces.ac.cn/archives/9379
  - 单点轨迹簇 φ_t(x|x0) = (x-x0)/t + x0 = x1，反解速度场 f = (x-x0)/t；
  - 特征线法给出 p_t(x|x0) = p1(x1)/t^d，叠加后 f_t = Σ w_i f_i；
  - 线性轨迹对任意先验 p1 都成立，高斯只是 p1=N(1,0.25) 的特例。
运行：python ch10_ode_construction_mid.py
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

rng = np.random.default_rng(0)
X0 = np.array([0.5, 0.5, 1.2, 1.7])      # 四个点源（0.5 出现两次）
MU1, SD1 = 1.0, 0.5                       # 先验 p1 = N(1, 0.25)


def log_p_single(x, t, x0):
    """p_t(x|x0) = p1(x1)/t，x1 = (x-x0)/t + x0。"""
    x1 = (x - x0) / t + x0
    return -0.5 * ((x1 - MU1) / SD1) ** 2 - np.log(np.sqrt(2 * np.pi) * SD1 * t)


def weights(x, t):
    lp = np.stack([log_p_single(x, t, x0) for x0 in X0])
    lp = lp - lp.max(axis=0)
    w = np.exp(lp)
    return w / w.sum(axis=0)


def velocity(x, t):
    """叠加后的速度场 f = Σ w_i (x-x0_i)/t。"""
    w = weights(x, t)
    f = np.zeros_like(x)
    for k, x0 in enumerate(X0):
        f += w[k] * (x - x0) / t
    return f


def log_p_mix(x, t):
    lp = np.stack([log_p_single(x, t, x0) for x0 in X0])
    m = lp.max(axis=0)
    return m + np.log(np.exp(lp - m).mean(axis=0))


def rk4_back(x_start, n=2000, t1=1e-3):
    ts = np.linspace(1.0, t1, n + 1)
    xs = np.empty((n + 1, x_start.size))
    x = x_start.copy()
    xs[0] = x
    for i in range(n):
        t, h = ts[i], ts[i + 1] - ts[i]
        k1 = velocity(x, t)
        k2 = velocity(x + 0.5 * h * k1, t + 0.5 * h)
        k3 = velocity(x + 0.5 * h * k2, t + 0.5 * h)
        k4 = velocity(x + h * k3, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs[i + 1] = x
    return ts, xs


# 1) Green 函数恒等式 p_t = p1(x1)/t
xg = rng.uniform(0.3, 1.8, 200)
tg = rng.uniform(0.2, 0.9, 200)
x0g = rng.choice(X0, 200)
p_direct = np.exp(log_p_single(xg, tg, x0g))
x1 = (xg - x0g) / tg + x0g
p_green = np.exp(-0.5 * ((x1 - MU1) / SD1) ** 2) / (np.sqrt(2 * np.pi) * SD1 * tg)
print('Green 恒等式最大相对误差: %.2e' % np.max(np.abs(p_direct - p_green) / p_green))

# 2) 速度场 = (x - E[x0|x_t])/t
w = weights(xg, tg)
mean_x0 = sum(w[k] * X0[k] for k in range(len(X0)))
f_rv = (xg - mean_x0) / tg
print('速度场与 (x-E[x0])/t 的最大偏差: %.2e' % np.max(np.abs(velocity(xg, tg) - f_rv)))

# 3) 连续性方程残差
xs = np.linspace(0.25, 1.95, 4001)
ts = np.arange(0.3, 0.851, 0.1)
dt, dx = 1e-3, xs[1] - xs[0]
res = []
for t in ts:
    p = np.exp(log_p_mix(xs, t))
    dpdt = (np.exp(log_p_mix(xs, t + dt)) - np.exp(log_p_mix(xs, t - dt))) / (2 * dt)
    fp = velocity(xs, t) * p
    dfp = (fp[2:] - fp[:-2]) / (2 * dx)
    res.append(np.max(np.abs(dpdt[1:-1] + dfp)) / np.max(np.abs(dpdt)))
print('连续性方程最大归一化残差: %.2e' % max(res))

# 4) 反向积分是否落到点源
xT = MU1 + SD1 * rng.normal(size=600)
ts, traj = rk4_back(xT)
dist = np.min(np.abs(traj[-1][:, None] - X0[None, :]), axis=1)
print('落点误差<0.01 的比例: %.3f，中位误差: %.2e' % (np.mean(dist < 0.01), np.median(dist)))
print('终点最小值/最大值: %.4f / %.4f' % (traj[-1].min(), traj[-1].max()))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
idx = rng.choice(xT.size, 40, replace=False)
for i in idx:
    axes[0].plot(ts, traj[:, i], color='steelblue', lw=0.7, alpha=0.6)
for x0 in np.unique(X0):
    axes[0].scatter([0], [x0], color='crimson', zorder=5, s=25)
axes[0].set_xscale('log')
axes[0].set_xlabel('t（对数）'); axes[0].set_ylabel('$x_t$')
axes[0].set_title('(a) 叠加后的生成轨线')
axes[0].grid(alpha=0.3)

axes[1].hist(traj[-1], bins=40, density=True, alpha=0.6, label='生成分布')
for x0, c in zip([0.5, 1.2, 1.7], ['crimson', 'orange', 'green']):
    axes[1].axvline(x0, color=c, ls='--', lw=1)
axes[1].set_xlabel('$x_0$'); axes[1].set_ylabel('密度')
axes[1].set_title('(b) 反推得到的 $p_0$')
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig('fig_05_10_ode_construction_mid.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_ode_construction_mid.png')
