# -*- coding: utf-8 -*-
"""
MoE 的几何意义：从 Dense 最优逼近出发

验证：Dense FFN 是 n 个 Expert 向量之和；正交近似下保留模长最大的 k 个
是最优稀疏逼近；模长排序几乎总能命中穷举最优；模长全相同时选择无收益。

运行：python ch09_moe_geometry.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations


def make_experts(rng, n, d, sigma=0.8):
    """随机方向 + 对数正态模长，模拟真实 FFN 中各 Expert 强弱不一。"""
    U = rng.normal(size=(n, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    mags = np.exp(rng.normal(0.0, sigma, size=n))
    return U * mags[:, None]


def rel_error(V, idx):
    """保留 idx 中的 Expert 后，与全体求和的相对误差。"""
    full = V.sum(axis=0)
    return np.linalg.norm(V[idx].sum(axis=0) - full) / (np.linalg.norm(full) + 1e-12)


def exhaustive_best(V, k):
    """穷举所有 k 子集，返回误差最小的子集。"""
    best, best_err = None, np.inf
    for S in combinations(range(len(V)), k):
        e = rel_error(V, list(S))
        if e < best_err:
            best, best_err = set(S), e
    return best, best_err


def main():
    rng = np.random.default_rng(2025)
    d, n = 256, 16

    # 1. Expert 向量之间的夹角
    V0 = make_experts(rng, n, d)
    U = V0 / np.linalg.norm(V0, axis=1, keepdims=True)
    off = np.abs(U @ U.T)
    mean_abs_cos = (off.sum() - n) / (n * n - n)

    # 2. Top-k by norm vs random k，并与穷举最优、模长全相同对照
    ks = np.arange(1, n + 1)
    err_top, err_rand, err_best, err_iso = [], [], [], []
    for k in ks:
        et, er, eb, ei = [], [], [], []
        for _ in range(60):
            V = make_experts(rng, n, d)
            idx = np.argsort(-np.linalg.norm(V, axis=1))[:k]
            et.append(rel_error(V, idx))
            er.append(rel_error(V, rng.choice(n, size=k, replace=False)))
            Vi = make_experts(rng, n, d, sigma=0.0)
            ei.append(rel_error(Vi, np.argsort(-np.linalg.norm(Vi, axis=1))[:k]))
            if k <= 4:
                eb.append(exhaustive_best(V, k)[1])
        err_top.append(np.mean(et)); err_rand.append(np.mean(er))
        err_iso.append(np.mean(ei)); err_best.append(np.mean(eb) if eb else np.nan)

    # 3. 模长排序命中穷举最优的比例
    n2, k2, hit, gap = 10, 3, 0, []
    for _ in range(300):
        V = make_experts(rng, n2, d)
        idx = set(np.argsort(-np.linalg.norm(V, axis=1))[:k2])
        best, be = exhaustive_best(V, k2)
        hit += (idx == best)
        gap.append(rel_error(V, list(idx)) - be)
    hit_rate = hit / 300

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(ks, err_top, 'o-', label='Top-k by norm')
    ax.plot(ks, err_rand, 's--', label='Random k')
    ax.plot(ks[:4], err_best[:4], '^:', label='Exhaustive optimum')
    ax.plot(ks, err_iso, 'd-.', alpha=0.7, label='Top-k, equal norms')
    ax.set_xlabel('k (number of experts kept)')
    ax.set_ylabel('relative approximation error')
    ax.set_title('Sparse approximation of the dense sum')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    V = make_experts(rng, n, d)
    norms = np.linalg.norm(V, axis=1)
    idx = set(np.argsort(-norms)[:4])
    ax.bar(np.arange(n), norms, color=['tab:red' if i in idx else 'tab:blue' for i in range(n)])
    ax.set_xlabel('expert index')
    ax.set_ylabel('||v_i||')
    ax.set_title('Kept experts (red) are the largest-norm ones')
    ax.text(0.30, 0.92, f'mean |cos| = {mean_abs_cos:.3f}\nhit optimum = {hit_rate:.1%}\n'
            f'k=4: top {err_top[3]:.3f} vs random {err_rand[3]:.3f}',
            transform=ax.transAxes, fontsize=10, va='top')

    plt.tight_layout()
    plt.savefig('fig_07_09_moe_geometry.png', dpi=150)

    print(f'Expert 平均 |cos|: {mean_abs_cos:.4f} (随机方向理论量级 {1/np.sqrt(d):.4f})')
    print(f'k=4 相对误差: Top-模长 {err_top[3]:.4f}, 随机 {err_rand[3]:.4f}, '
          f'穷举最优 {err_best[3]:.4f}')
    print(f'模长排序命中穷举最优: {hit_rate:.1%}, 平均误差差距 {np.mean(gap):.2e}')
    print(f'模长全相同（sigma=0）时 k=4 误差: {err_iso[3]:.4f} —— 选择不再有优势')
    print('已保存 fig_07_09_moe_geometry.png')


if __name__ == '__main__':
    main()
