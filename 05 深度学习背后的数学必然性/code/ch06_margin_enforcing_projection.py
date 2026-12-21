# -*- coding: utf-8 -*-
"""
强制间隔投影（Margin-Enforcing Projection, MEP）

给定分数向量 x 与正类掩码 mask，求
    P_m(x) = argmin_z d(z, x)  s.t.  min(z[pos]) - max(z[neg]) >= m
分别实现 L1 与 L2 两个版本，并与暴力优化结果对照。

运行：python ch06_margin_enforcing_projection.py
"""

import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def l1_mep(x, mask, margin):
    """L1 版 MEP：一次排序即可，复杂度 O(n log n)。"""
    x = np.asarray(x, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    u = np.where(mask, x, x + margin)
    u = np.sort(u)
    # 最优 l 是全体边界点中第 (n-k) 小的元素（n-k 为负类个数）
    l = u[(~mask).sum() - 1]
    return np.where(mask, np.maximum(x, l), np.minimum(x, l - margin))


def _l2_fprime(l, x, mask, margin):
    pos = x[mask]
    neg = x[~mask]
    return 2.0 * (np.maximum(l - pos, 0).sum() - np.maximum(neg + margin - l, 0).sum())


def l2_mep(x, mask, margin):
    """L2 版 MEP：在分段线性导数 f'(l) 上找零点。"""
    x = np.asarray(x, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    u = np.sort(np.where(mask, x, x + margin))
    # 边界点之间的每个区间内 f' 是直线，找到变号区间后线性插值
    for a, b in zip(u[:-1], u[1:]):
        fa, fb = _l2_fprime(a, x, mask, margin), _l2_fprime(b, x, mask, margin)
        if fa == 0:
            return np.where(mask, np.maximum(x, a), np.minimum(x, a - margin))
        if fa * fb <= 0 and b > a:
            l = a - fa * (b - a) / (fb - fa)
            return np.where(mask, np.maximum(x, l), np.minimum(x, l - margin))
    # 数值兜底：二分
    lo, hi = u[0] - 10.0, u[-1] + 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _l2_fprime(mid, x, mask, margin) > 0:
            hi = mid
        else:
            lo = mid
    l = 0.5 * (lo + hi)
    return np.where(mask, np.maximum(x, l), np.minimum(x, l - margin))


def brute_force(x, mask, margin, p=2):
    """独立数值解：在 l 上做稠密网格 + 局部细化，返回最优 z(l)。"""
    x = np.asarray(x, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    u = np.sort(np.where(mask, x, x + margin))
    grid = np.linspace(u[0] - 5.0, u[-1] + 5.0, 20001)

    def obj_scalar(l):
        z = np.where(mask, np.maximum(x, l), np.minimum(x, l - margin))
        return np.abs(z - x).sum() if p == 1 else 0.5 * np.sum((z - x) ** 2)

    Z = np.where(mask[None, :], np.maximum(x[None, :], grid[:, None]),
                 np.minimum(x[None, :], grid[:, None] - margin))
    D = Z - x[None, :]
    vals = np.abs(D).sum(axis=1) if p == 1 else 0.5 * np.sum(D ** 2, axis=1)
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    # 在最优网格点邻域内再做一次黄金分割细化
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(obj_scalar, bounds=(lo, hi), method='bounded',
                          options={'xatol': 1e-14})
    l = res.x
    return np.where(mask, np.maximum(x, l), np.minimum(x, l - margin))


def gap_metric(z, mask):
    return np.min(z[mask]) - np.max(z[~mask])


def main():
    rng = np.random.default_rng(7)

    # ---------- 1. 小规模与暴力解对照（只比较目标值，L1 解可能不唯一） ----------
    n, k = 6, 2
    err_l1, err_l2 = [], []
    tries = 0
    while len(err_l1) < 60 and tries < 2000:
        tries += 1
        x = rng.normal(size=n)
        mask = np.zeros(n, dtype=bool)
        mask[rng.choice(n, k, replace=False)] = True
        m = rng.uniform(0.2, 1.5)
        if gap_metric(x, mask) >= m:
            continue
        z1 = l1_mep(x, mask, m)
        z2 = l2_mep(x, mask, m)
        b1 = brute_force(x, mask, m, p=1)
        b2 = brute_force(x, mask, m, p=2)
        err_l1.append(abs(np.abs(z1 - x).sum() - np.abs(b1 - x).sum()))
        err_l2.append(abs(0.5 * np.sum((z2 - x) ** 2) - 0.5 * np.sum((b2 - x) ** 2)))

    # ---------- 2. 批量随机测试：可行性、最小改动性与 KKT ----------
    batch_gap, batch_move, batch_kkt, batch_counter = [], [], [], 0
    for _ in range(600):
        n = rng.integers(4, 20)
        k = rng.integers(1, n)
        x = rng.normal(scale=2.0, size=n)
        mask = np.zeros(n, dtype=bool)
        mask[rng.choice(n, k, replace=False)] = True
        m = rng.uniform(0.1, 2.0)
        if gap_metric(x, mask) >= m:
            continue
        batch_counter += 1
        for solver in (l1_mep, l2_mep):
            z = solver(x, mask, m)
            batch_gap.append(abs(gap_metric(z, mask) - m))   # |gap - m| 应接近 0
            # 只允许“被压下去的正类”与“被抬上来的负类”移动
            wrong = np.any(z[mask] < x[mask] - 1e-9) or np.any(z[~mask] > x[~mask] + 1e-9)
            batch_move.append(1.0 if wrong else 0.0)
        # L2 的一阶最优性：f'(l)=0
        z2 = l2_mep(x, mask, m)
        l = np.min(z2[mask])
        batch_kkt.append(abs(_l2_fprime(l, x, mask, m)))

    # ---------- 3. 一个直观例子 ----------
    x = np.array([1.2, 0.9, 0.7, -0.1, -0.4, -0.9, -1.3, 0.2])
    mask = np.zeros(len(x), dtype=bool)
    mask[[0, 3, 7]] = True          # 正类：索引 0,3,7
    m = 1.0
    z1 = l1_mep(x, mask, m)
    z2 = l2_mep(x, mask, m)

    # ---------- 4. 距离随 margin 的变化 ----------
    ms = np.linspace(0.0, 3.0, 100)
    d1 = [np.abs(l1_mep(x, mask, mm) - x).sum() for mm in ms]
    d2 = [np.linalg.norm(l2_mep(x, mask, mm) - x) for mm in ms]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    idx = np.arange(len(x))
    ax = axes[0, 0]
    ax.vlines(idx - 0.15, 0, x, color='C0', lw=1.5, label='原始 x')
    ax.plot(idx - 0.15, x, 'o', color='C0')
    ax.plot(idx + 0.15, z1, 's-', color='C1', label='L1 投影')
    ax.plot(idx + 0.15, z2, '^-', color='C2', label='L2 投影')
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_title('MEP 示例：正类最小值与负类最大值拉开 m=1')
    ax.set_xlabel('维度索引'); ax.set_ylabel('分数'); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(ms, d1, label=r'$\|z^*-x\|_1$')
    ax.plot(ms, d2, label=r'$\|z^*-x\|_2$')
    ax.set_title('投影距离随 margin 单调增长')
    ax.set_xlabel('margin m'); ax.set_ylabel('到原点的距离'); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.hist(err_l1, bins=20, alpha=0.7, label='L1 目标值差')
    ax.hist(err_l2, bins=20, alpha=0.7, label='L2 目标值差')
    ax.set_yscale('log')
    ax.set_title('闭式解与暴力优化的目标值差异')
    ax.set_xlabel('|目标值差|'); ax.set_ylabel('频数'); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.hist(batch_gap, bins=30, alpha=0.8, color='C3')
    ax.set_title('随机测试：|gap(z*) - m| 的分布')
    ax.set_xlabel('间隔残差'); ax.set_ylabel('频数')
    ax.text(0.05, 0.72, f'测试组数 = {batch_counter}\n'
                       f'最大间隔残差 = {max(batch_gap):.2e}\n'
                       f'错误移动比例 = {np.mean(batch_move):.2%}\n'
                       f'L2 最大 |f\'(l)| = {max(batch_kkt):.2e}',
            transform=ax.transAxes, fontsize=9)

    plt.tight_layout()
    plt.savefig('fig_05_06_margin_projection.png', dpi=150)
    print('L1 最大误差:', max(err_l1))
    print('L2 最大误差:', max(err_l2))
    print('最大间隔残差:', max(batch_gap))
    print('错误移动比例:', np.mean(batch_move))
    print('L2 最大一阶条件残差:', max(batch_kkt))
    print('测试组数:', batch_counter)
    print('已保存 fig_05_06_margin_projection.png')


if __name__ == '__main__':
    main()
