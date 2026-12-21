# -*- coding: utf-8 -*-
"""
矩阵参数的奇异值熵越高越好吗？

在单纯形上均匀采样奇异值分布，计算熵的分布：
  E[H] ~ log n - (1 - gamma)
  E[H_q] ~ log n - log Gamma(q+1)/(q-1)
并用蒙特卡洛验证。

运行：python ch06_singular_value_entropy.py
"""

import numpy as np
from scipy.special import gammaln
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

EULER = 0.5772156649015329


def sample_simplex(n, size, rng):
    """单纯形均匀采样：Exp(1) 归一化。"""
    x = rng.exponential(scale=1.0, size=(size, n))
    return x / x.sum(axis=1, keepdims=True)


def shannon_entropy(p):
    return -np.sum(p * np.log(p), axis=-1)


def renyi_entropy(p, q):
    if abs(q - 1.0) < 1e-12:
        return shannon_entropy(p)
    return -np.log(np.sum(p ** q, axis=-1)) / (q - 1.0)


def main():
    rng = np.random.default_rng(42)

    # ---------- 1. 不同 n 下的平均香农熵 ----------
    ns = np.array([10, 20, 50, 100, 200, 500, 1000, 2000])
    samples = 4000
    mean_h, theory_h = [], []
    for n in ns:
        p = sample_simplex(n, samples, rng)
        mean_h.append(shannon_entropy(p).mean())
        theory_h.append(np.log(n) - (1 - EULER))

    # ---------- 2. n=500 的熵分布 ----------
    n = 500
    p = sample_simplex(n, 20000, rng)
    h = shannon_entropy(p)
    mu, sd = h.mean(), h.std()

    # ---------- 3. 一般 Rényi 熵：q 扫描 ----------
    n_q = 200
    qs = np.array([0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0])
    pq = sample_simplex(n_q, 4000, rng)
    mean_hq = [renyi_entropy(pq, q).mean() for q in qs]
    theory_hq = []
    for q in qs:
        if abs(q - 1.0) < 1e-12:
            theory_hq.append(np.log(n_q) - (1 - EULER))
        else:
            theory_hq.append(np.log(n_q) - (gammaln(q + 1.0)) / (q - 1.0))

    # ---------- 4. 有效秩 = exp(H) ----------
    eff_rank = np.exp(h) / n

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.plot(ns, mean_h, 'o-', label='蒙特卡洛均值')
    ax.plot(ns, theory_h, 's--', label=r'$\log n-(1-\gamma)$')
    ax.plot(ns, np.log(ns), ':', color='gray', label=r'最大熵 $\log n$')
    ax.set_xscale('log')
    ax.set_title('平均奇异值熵比最大熵低约 0.42 nat')
    ax.set_xlabel('维度 n'); ax.set_ylabel('熵'); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.hist(h, bins=60, density=True, alpha=0.75, color='C0', label='样本直方图')
    xs = np.linspace(h.min(), h.max(), 400)
    ax.plot(xs, np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
            'r-', lw=2, label='正态拟合')
    ax.axvline(np.log(n), color='gray', ls=':', label=r'$\log n$')
    ax.axvline(mu, color='C3', ls='--', label='概率密度峰值')
    ax.set_title(f'n={n}：熵密度集中在均值附近')
    ax.set_xlabel('香农熵'); ax.set_ylabel('概率密度'); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(qs, mean_hq, 'o-', label='蒙特卡洛')
    ax.plot(qs, theory_hq, 's--', label=r'$\log n-\frac{\log\Gamma(q+1)}{q-1}$')
    ax.set_title(f'n={n_q}：一般 Rényi 熵的平均值')
    ax.set_xlabel('q'); ax.set_ylabel(r'$E[H_q]$'); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.hist(eff_rank, bins=60, alpha=0.8, color='C2')
    ax.axvline(np.exp(mu) / n, color='r', ls='--',
               label=f'均值处 exp(E[H])/n = {np.exp(mu) / n:.3f}')
    ax.axvline(1.0, color='gray', ls=':', label='满秩')
    ax.set_title('有效秩占满秩的比例（n=500）')
    ax.set_xlabel(r'$e^{H}/n$'); ax.set_ylabel('频数'); ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_05_06_sv_entropy.png', dpi=150)
    print('n=500 平均熵:', mu)
    print('理论 log n-(1-gamma):', np.log(n) - (1 - EULER))
    print('样本标准差:', sd)
    print('有效秩比例均值:', eff_rank.mean())
    print('q=2 平均熵:', renyi_entropy(pq, 2.0).mean(),
          ' 理论 log(n/2):', np.log(n_q / 2))
    print('已保存 fig_05_06_sv_entropy.png')


if __name__ == '__main__':
    main()
