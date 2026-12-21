"""
生成扩散模型漫谈（二十七）：将步长作为条件输入（Shortcut Models）
参考：https://spaces.ac.cn/archives/10617
  - Euler 差分只在 ε→0 时精确；Shortcut 让 v 以步长 ε 为额外条件。
  - 自洽正则：v(x,t,2ε)=[v(x,t,ε)+v(x+εv(x,t,ε),t+ε,ε)]/2。
  - ε 取 0,2^-7,...,1 共 9 个值，用 Embedding 输入。
用 dx/dt=-x³（解 x_ε=x/sqrt(1+2εx²)）验证恒等式并对比 Euler 与 Shortcut。
运行：python ch10_shortcut.py
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
RNG = np.random.default_rng(0)


def flow_exact(x, eps):
    """dx/dt=-x³ 走时间 eps 的精确解。"""
    return x / np.sqrt(1 + 2 * eps * x ** 2)


def v_true(x, eps):
    """区间平均速度（Shortcut 的回归目标）；eps=0 时退化为瞬时速度 -x³。"""
    eps = np.asarray(eps, dtype=float)
    out = -np.asarray(x, dtype=float) ** 3
    m = eps > 0
    out = np.where(m, (flow_exact(x, eps) - x) / np.where(m, eps, 1.0), out)
    return out


# ---------- 1) 自洽性恒等式的数值验证 ----------
xs = RNG.uniform(-1, 1, size=5000)
err_id = 0.0
for eps in [2 ** -3, 2 ** -2, 2 ** -1, 1.0]:
    lhs = v_true(xs, 2 * eps)
    rhs = 0.5 * (v_true(xs, eps) + v_true(flow_exact(xs, eps), eps))
    err_id = max(err_id, float(np.abs(lhs - rhs).max()))
print('=== 自洽性恒等式 v(x,2ε)=[v(x,ε)+v(F_ε(x),ε)]/2 ===')
print(f'  max |lhs-rhs| = {err_id:.2e}  (在 ε=2^-3..1 上)')

# ---------- 2) 用有限特征"学"一个 ε-条件速度场 ----------
EPS_GRID = 2.0 ** (-7 + np.arange(8))          # 与论文一致的 2^-7..1
N_TRAIN = 20000
x_tr = RNG.uniform(-1, 1, N_TRAIN)
# 论文里 3/4 的样本用于 ε=0 的 L1，1/4 用于 L2 的自洽项
eps_tr = np.where(RNG.random(N_TRAIN) < 0.75, 0.0,
                  EPS_GRID[RNG.integers(len(EPS_GRID), size=N_TRAIN)])
y_tr = v_true(x_tr, eps_tr)


def features(x, eps):
    x = np.asarray(x, dtype=float)
    e = np.asarray(eps, dtype=float)
    return np.stack([x, x ** 3, x ** 5,
                     e * x, e * x ** 3, e * x ** 5,
                     e ** 2 * x, e ** 2 * x ** 3, e ** 2 * x ** 5], axis=-1)


w, *_ = np.linalg.lstsq(features(x_tr, eps_tr), y_tr, rcond=None)
v_hat = lambda x, eps: features(x, eps) @ w

fit_mse = float(np.mean((v_hat(x_tr, eps_tr) - y_tr) ** 2))
fit_zero = float(np.mean((v_hat(xs, 0.0) - (-xs ** 3)) ** 2))
print('=== 有限特征模型 v_hat(x,ε) ===')
print(f'  拟合 MSE={fit_mse:.3e}; ε=0 处对 -x³ 的 MSE={fit_zero:.3e}')

# ---------- 3) 采样误差：Euler vs Shortcut ----------
x0 = RNG.uniform(-1, 1, 5000)
target = flow_exact(x0, 1.0)


def sample(vfun, m, use_eps):
    x = x0.copy()
    for k in range(m):
        eps = 1.0 / m
        x = x + eps * (vfun(x, eps) if use_eps else vfun(x, 0.0))
    return x


nfe_list = [1, 2, 4, 8, 16]
err_euler = [float(np.mean(np.abs(sample(v_hat, m, False) - target))) for m in nfe_list]
err_short = [float(np.mean(np.abs(sample(v_hat, m, True) - target))) for m in nfe_list]
err_exact = float(np.mean(np.abs(v_hat(x0, 1.0) * 0 + flow_exact(x0, 1.0) - target)))
print('=== 采样平均绝对误差 vs NFE ===')
for i, m in enumerate(nfe_list):
    print(f'  NFE={m:2d}: Euler={err_euler[i]:.4f}, Shortcut={err_short[i]:.4f}')

# 一步误差：精确平均速度可以达到 0
print(f'  参考: 用精确平均速度一步生成的误差 = {err_exact:.2e}')

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
xg = np.linspace(-1, 1, 400)
for eps, ls in [(0.5, '-'), (1.0, '--')]:
    axes[0].plot(xg, flow_exact(xg, eps), color='k', ls=ls, lw=1.6,
                 label=f'exact $F_{{{eps}}}$')
    axes[0].plot(xg, xg + eps * v_hat(xg, eps), color='tab:green', ls=ls, lw=1.2,
                 alpha=0.9, label=f'shortcut $\\epsilon$={eps}')

axes[0].plot(xg, xg + xg ** 3, color='tab:red', ls=':', lw=1.2,
             label='Euler ($\\epsilon$=1)')
axes[0].set_xlabel('$x_t$'); axes[0].set_ylabel('$x_{t+\\epsilon}$')
axes[0].set_title('(a) one-step map: Euler vs Shortcut')
axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

axes[1].loglog(nfe_list, err_euler, 'o-', label='Euler (no $\\epsilon$ input)')
axes[1].loglog(nfe_list, err_short, 's-', label='Shortcut ($\\epsilon$ input)')
axes[1].set_xlabel('NFE'); axes[1].set_ylabel('mean absolute error')
axes[1].set_title('(b) step-size conditioning pays off')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_05_10_shortcut.png', dpi=150)
plt.close()
print('图片已保存: fig_05_10_shortcut.png')
