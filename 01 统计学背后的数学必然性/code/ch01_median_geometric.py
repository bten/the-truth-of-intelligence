# -*- coding: utf-8 -*-
"""
中位数（Median）简介
  - 均值 vs 中位数的崩溃点（Breakdown Point）；
  - 优化视角：mean = argmin sum (x-mu)^2，median = argmin sum |x-mu|；
  - 高维推广：几何中位数（Weiszfeld 迭代）与 alpha-族估计。

运行：python ch01_median_geometric.py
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


def weiszfeld(X, iters=200, tol=1e-10):
    mu = X.mean(axis=0)
    for _ in range(iters):
        d = np.linalg.norm(X - mu, axis=1)
        d = np.maximum(d, 1e-12)
        w = 1.0 / d
        mu_new = (w[:, None] * X).sum(axis=0) / w.sum()
        if np.linalg.norm(mu_new - mu) < tol:
            mu = mu_new
            break
        mu = mu_new
    return mu


def alpha_estimate(x, alpha, iters=500):
    mu = np.mean(x)
    for _ in range(iters):
        d = np.abs(x - mu) + 1e-12
        w = d ** (alpha - 2)
        mu_new = (w * x).sum() / w.sum()
        if abs(mu_new - mu) < 1e-12:
            break
        mu = mu_new
    return mu_new


def main():
    rng = np.random.default_rng(0)

    # ---------- 1. 崩溃点 ----------
    base = rng.normal(0, 1, 400)
    fracs = np.linspace(0, 0.6, 25)
    mean_val, med_val = [], []
    for f in fracs:
        n_out = int(f * base.size)
        x = np.concatenate([base[:-n_out] if n_out else base,
                            np.full(n_out, 1e4)])
        mean_val.append(np.mean(x))
        med_val.append(np.median(x))

    # ---------- 2. 二维几何中位数 ----------
    cloud = rng.normal(0, 1, (80, 2))
    outliers = rng.normal(6, 0.5, (8, 2))
    X = np.vstack([cloud, outliers])
    gmed = weiszfeld(X)
    coord_med = np.median(X, axis=0)
    mean_pt = X.mean(axis=0)

    # ---------- 3. alpha-族的一维估计 ----------
    x1 = np.concatenate([rng.normal(0, 1, 60), [12.0]])
    alphas = np.array([0.5, 0.8, 1.0, 1.5, 2.0, 3.0])
    est = [alpha_estimate(x1, a) for a in alphas]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    ax.plot(fracs, mean_val, 'o-', ms=3, label='均值')
    ax.plot(fracs, med_val, 's-', ms=3, label='中位数')
    ax.axvline(0.5, color='gray', ls=':', lw=1)
    ax.set_yscale('symlog')
    ax.set_xlabel('异常值比例')
    ax.set_ylabel('估计值')
    ax.set_title('崩溃点：均值≈0%，中位数=50%')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.scatter(cloud[:, 0], cloud[:, 1], s=12, alpha=0.6, label='正常点')
    ax.scatter(outliers[:, 0], outliers[:, 1], s=18, c='C3', label='异常点')
    for pt, name, color in [(mean_pt, '均值', 'C1'), (coord_med, '坐标中位数', 'C2'),
                            (gmed, '几何中位数', 'C0')]:
        ax.scatter(*pt, marker='*', s=220, c=color, edgecolor='k', label=name)
    ax.set_title('二维位置估计：几何中位数抗异常值')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(alphas, est, 'o-')
    ax.axhline(np.median(x1), color='C2', ls='--', label='中位数')
    ax.axhline(np.mean(x1), color='C1', ls=':', label='均值')
    ax.set_xlabel(r'$\alpha$（目标 $\sum\|x_i-\mu\|_2^\alpha$）')
    ax.set_ylabel('估计值')
    ax.set_title(r'$\alpha<2$ 更抗异常，$\alpha=2$ 退化为均值')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_01_01_median.png', dpi=150)
    print('几何中位数:', gmed)
    print('坐标中位数:', coord_med)
    print('均值:', mean_pt)
    print('已保存 fig_01_01_median.png')


if __name__ == '__main__':
    main()
