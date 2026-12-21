# -*- coding: utf-8 -*-
"""
DyT：用梯度近似寻找 Normalization 的替代品

RMS Norm 的雅可比为 (1/ρ)(I - yy^T/d)，只保留对角元并假设 ρ 为常数，
解微分方程得 y_i = √d tanh(x_i/(ρ√d))，即 DyT；把 ρ 换成 x_i/y_i
得 DyISRU：y_i = √d x_i/√(x_i²+C)。两者只能还原对角梯度。

运行：python ch10_dyt.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rmsnorm_stats(x):
    d = len(x)
    rho = np.linalg.norm(x) / np.sqrt(d)
    y = x / rho
    return d, rho, y


def dyt_derivative(x, rho):
    d = len(x)
    a = 1.0 / (rho * np.sqrt(d))
    return np.sqrt(d) * a * (1.0 - np.tanh(a * x) ** 2)


def isru_derivative(x, C):
    d = len(x)
    return np.sqrt(d) * C / (x ** 2 + C) ** 1.5


def best_C(x, target, lo=0.1, hi=10.0, num=800):
    """在 [lo*d, hi*d] 内搜索最优的共享常数 C（C 应与维度同阶）。"""
    d = len(x)
    Cs = np.exp(np.linspace(np.log(lo * d), np.log(hi * d), num))
    errs = [np.mean((isru_derivative(x, C) - target) ** 2) for C in Cs]
    return float(Cs[int(np.argmin(errs))])


def cosine(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30)


def grad_cosine(d, trials=20, seed=0):
    rng = np.random.default_rng(seed)
    out = {'DyT': [], 'DyISRU': []}
    for _ in range(trials):
        x = rng.normal(size=d)
        _, rho, y = rmsnorm_stats(x)
        J = (1.0 / rho) * (np.eye(d) - np.outer(y, y) / d)
        Jdiag = (1.0 / rho) * (1.0 - y ** 2 / d)
        C = best_C(x, Jdiag)
        g = rng.normal(size=d)
        out['DyT'].append(cosine(J @ g, dyt_derivative(x, rho) * g))
        out['DyISRU'].append(cosine(J @ g, isru_derivative(x, C) * g))
    return {k: float(np.mean(v)) for k, v in out.items()}

def main():
    rng = np.random.default_rng(1)
    d = 256
    x = rng.normal(size=d)
    d, rho, y = rmsnorm_stats(x)
    Jdiag = (1.0 / rho) * (1.0 - y ** 2 / d)
    dyt = dyt_derivative(x, rho)
    C = best_C(x, Jdiag)
    isru = isru_derivative(x, C)

    dims = [16, 32, 64, 128, 256, 512, 1024]
    c_dyt = [grad_cosine(m)['DyT'] for m in dims]
    c_isru = [grad_cosine(m)['DyISRU'] for m in dims]
    order = np.argsort(x)
    rel_isru = np.abs(isru - Jdiag) / np.abs(Jdiag)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    ax.plot(x[order], Jdiag[order], '.', ms=3, label='exact RMSNorm diag', color='k')
    ax.plot(x[order], dyt[order], '-', lw=1.2, label='DyT derivative', color='tab:red')
    ax.plot(x[order], isru[order], '--', lw=1.2, label='DyISRU derivative', color='tab:blue')
    ax.set_xlabel('x_i')
    ax.set_ylabel('dy_i / dx_i')
    ax.set_title(f'Diagonal Jacobian, d={d}')
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.semilogx(dims, c_dyt, 'o-', label='DyT', base=2)
    ax.semilogx(dims, c_isru, 's--', label='DyISRU', base=2)
    ax.semilogx(dims, [1 - 1 / (2 * m) for m in dims], ':', label='1 - 1/(2d)')
    ax.set_xlabel('dimension d')
    ax.set_ylabel('cosine(gradient)')
    ax.set_title('Gradient direction preservation')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.hist(rel_isru, bins=30, alpha=0.7, color='tab:blue', label='DyISRU relative error')
    ax.axvline(np.abs(dyt - Jdiag).mean() / np.abs(Jdiag).mean(),
               color='tab:red', ls='--', label='DyT mean rel. error')
    ax.set_xlabel('relative error of diagonal gradient')
    ax.set_ylabel('#coordinates')
    ax.set_title(f'Element-wise approximation error (d={d})')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_07_10_dyt.png', dpi=150)

    print(f'd={d}: DyT 对角梯度的最大绝对误差 {np.abs(dyt - Jdiag).max():.2e}')
    print(f'd={d}: DyISRU 最优 C={C:.1f}，平均相对误差 {rel_isru.mean():.4f}，'
          f'最大 {rel_isru.max():.4f}')
    print(f'd=256 梯度余弦: DyT={c_dyt[4]:.5f}, DyISRU={c_isru[4]:.5f} '
          f'(理论 1-1/(2d)={1 - 1 / 512:.5f})')
    print(f'd=1024 梯度余弦: DyT={c_dyt[-1]:.5f}, DyISRU={c_isru[-1]:.5f}')
    print('已保存 fig_07_10_dyt.png')


if __name__ == '__main__':
    main()
