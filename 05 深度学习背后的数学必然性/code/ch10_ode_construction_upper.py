# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（十四）：构建ODE的一般步骤（上）
参考：https://spaces.ac.cn/archives/9370
  - 把连续性方程写成 (d+1) 维散度方程 ∇·u=0，用格林函数拆成单点问题；
  - 各向同性解 G ∝ (t, x-x0)/(t^2+|x-x0|^2)^((d+1)/2)，自动满足初值与归一化；
  - 时空分离解可由累积概率 ψ_t(r) 反向构造，高斯扩散是其中一个特例。
运行：python ch10_ode_construction_upper.py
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

rng = np.random.default_rng(1)


def trapz(y, x):
    return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))


def G_field(t, x, x0, d):
    """各向同性格林函数：返回 (t, x-x0)/(t^2+|x-x0|^2)^((d+1)/2)。"""
    dx = x - x0
    r2 = t ** 2 + np.sum(dx ** 2)
    g = np.concatenate(([t], dx))
    return g / r2 ** ((d + 1) / 2)


def divergence(t, x, x0, d, h=1e-5):
    """对 (t, x) 的 d+1 维散度，中心差分。"""
    div = (G_field(t + h, x, x0, d)[0] - G_field(t - h, x, x0, d)[0]) / (2 * h)
    for k in range(d):
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        div += (G_field(t, xp, x0, d)[k + 1] - G_field(t, xm, x0, d)[k + 1]) / (2 * h)
    return div


print('=== 各向同性格林函数的散度（应恒为 0）===')
for d in (2, 5):
    errs = []
    for _ in range(40):
        t = rng.uniform(0.2, 2.0)
        x = rng.normal(size=d) * 0.8
        x0 = rng.normal(size=d) * 0.8
        g = G_field(t, x, x0, d)
        scale = np.linalg.norm(g) / max(np.linalg.norm(x - x0), t)
        errs.append(abs(divergence(t, x, x0, d)) / scale)
    print('  d=%d 最大归一化散度: %.2e' % (d, max(errs)))

# 归一化积分：d=2 时 ∫G1 dx = 2π，且与 t、x0 无关
print('=== 归一化积分（d=2，理论值 2π=6.283185）===')
u = np.linspace(np.log(1e-4), np.log(1e6), 400001)
r = np.exp(u)
for t in (0.2, 1.0, 5.0):
    val = trapz((2 * np.pi * t / (t ** 2 + r ** 2) ** 1.5) * r * r, u)
    print('  t=%.1f 积分=%.6f，相对偏差=%.2e' % (t, val, abs(val - 2 * np.pi) / (2 * np.pi)))

# 高斯扩散作为特例：sigma_t = t，phi = N(r;0,t^2)，phi_vec = (sigma_dot/sigma)*phi*(x-x0)
print('=== 高斯条件核的散度与速度场 ===')
errs, rv_err = [], []
for _ in range(30):
    t = rng.uniform(0.3, 2.0)
    x0 = rng.normal(size=2) * 0.5
    x = x0 + rng.normal(size=2) * t
    dx = x - x0
    p = np.exp(-np.sum(dx ** 2) / (2 * t ** 2)) / (2 * np.pi * t ** 2)
    vec = p * dx / t                      # (sigma_dot/sigma) = 1/t
    # 构造 (phi, vec)，检验散度
    h = 1e-5
    def field(tt, xx):
        dd = xx - x0
        pp = np.exp(-np.sum(dd ** 2) / (2 * tt ** 2)) / (2 * np.pi * tt ** 2)
        return np.concatenate(([pp], pp * dd / tt))
    div = (field(t + h, x)[0] - field(t - h, x)[0]) / (2 * h)
    for k in range(2):
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        div += (field(t, xp)[k + 1] - field(t, xm)[k + 1]) / (2 * h)
    errs.append(abs(div) / (np.linalg.norm(vec) / t + p / t))
    rv_err.append(np.linalg.norm(vec / p - dx / t) / np.linalg.norm(dx / t))
print('  最大归一化散度: %.2e；u_>1/u_1 与 (x-x0)/t 的最大相对偏差: %.2e'
      % (max(errs), max(rv_err)))

# 反向构造：psi_t(r)=1-exp(-r/t)，对应 phi_r 与 phi_vec，检验散度与归一化
print('=== 由累积概率 psi_t(r)=1-exp(-r/t) 反向构造 ===')
errs = []
for _ in range(30):
    t = rng.uniform(0.3, 2.0)
    x0 = rng.normal(size=2) * 0.5
    x = x0 + rng.normal(size=2) * t
    h = 1e-5

    def field(tt, xx):
        rr = np.linalg.norm(xx - x0)
        phi = np.exp(-rr / tt) / (tt * max(rr, 1e-12))   # (1/r^{d-1}) dpsi/dr
        gvec = np.exp(-rr / tt) * rr / tt ** 2 / max(rr, 1e-12) ** 2 * (xx - x0)
        return np.concatenate(([phi], gvec))

    div = (field(t + h, x)[0] - field(t - h, x)[0]) / (2 * h)
    for k in range(2):
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        div += (field(t, xp)[k + 1] - field(t, xm)[k + 1]) / (2 * h)
    errs.append(abs(div) / (abs(field(t, x)[0]) / t
                            + np.linalg.norm(field(t, x)[1:]) / max(np.linalg.norm(x - x0), 1e-12)))
print('  反向构造场的最大归一化散度: %.2e' % max(errs))

rr = np.linspace(1e-4, 20, 200000)
mass = trapz(2 * np.pi * np.exp(-rr / 1.0) / 1.0 * rr, rr)
print('  t=1 时 ∫phi dx = %.6f，除以 S_1=2π 后为 %.6f' % (mass, mass / (2 * np.pi)))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for t in (0.4, 1.0, 2.0):
    g = np.exp(-rr ** 2 / (2 * t ** 2)) / (2 * np.pi * t ** 2)
    axes[0].plot(rr, 2 * np.pi * rr * g, label='t=%.1f' % t)
axes[0].set_xlim(0, 8); axes[0].legend(fontsize=8)
axes[0].set_xlabel('r'); axes[0].set_ylabel('径向密度')
axes[0].set_title('(a) 高斯条件核的径向密度')
axes[0].grid(alpha=0.3)

grid = np.linspace(-2, 2, 25)
X, Y = np.meshgrid(grid, grid)
t0 = 0.8
U = np.zeros_like(X); V = np.zeros_like(Y)
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        g = G_field(t0, np.array([X[i, j], Y[i, j]]), np.zeros(2), 2)
        U[i, j], V[i, j] = g[1], g[2]
axes[1].streamplot(X, Y, U, V, color='teal', density=1.1)
axes[1].set_title('(b) t=0.8 的格林函数场线')
axes[1].set_xlabel('$x_1$'); axes[1].set_ylabel('$x_2$')
plt.tight_layout()
plt.savefig('fig_05_10_ode_construction_upper.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_ode_construction_upper.png')
