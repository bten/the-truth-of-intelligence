"""
Hubness 现象：高维 k 近邻的“财富集中” —— 数值验证
参考：苏剑林《“维度灾难”之Hubness现象浅析》
      https://spaces.ac.cn/archives/9147

要点：
1. n 维单位球与其外切正方体的体积比
       V_n / 2^n = [pi^{n/2} / Gamma(n/2+1)] / 2^n -> 0,
   即“高维球相对于外切立方体微不足道”。
2. 对 N 个点，统计每个点落入其他点 k 近邻的次数，称为 Hub 值：
       Hub_j = #{ i != j : x_j 属于 x_i 的 k 近邻 }.
   高维下 Hub 值分布高度偏斜：少数点垄断了大量 k 近邻位置。
3. 距离平方和最小的点是均值，故越靠近密度中心的点越容易成为 Hub。

本脚本比较 d=2 与 d=100 等维度下的 Hub 值分布、基尼系数与
“前 5% 点占据的 k 近邻份额”，并复现体积比的坍缩曲线。
"""

import numpy as np
from scipy.special import gammaln
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def ball_cube_ratio(n):
    """n 维单位球体积 / 外切正方体体积（边长 2）。"""
    logV = 0.5 * n * np.log(np.pi) - gammaln(0.5 * n + 1.0)
    return np.exp(logV - n * np.log(2.0))


def hub_values(X, k):
    """返回每个点的 Hub 值（出现在多少个其他点的 k 近邻中）。"""
    N = X.shape[0]
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    idx = np.argpartition(D, k, axis=1)[:, :k]  # 每行 k 个最近邻的下标
    return np.bincount(idx.ravel(), minlength=N).astype(float)


def gini(v):
    """基尼系数：0 表示完全均等，1 表示完全垄断。"""
    v = np.sort(np.asarray(v, dtype=float))
    n = v.size
    if v.sum() == 0:
        return 0.0
    return (n + 1 - 2.0 * np.sum(np.cumsum(v)) / v.sum()) / n


def main():
    rng = np.random.default_rng(9147)
    N, k = 3000, 10
    dims = [2, 10, 50, 100, 200]
    stats = {}

    print(f'[1] 体积比 V_n/2^n：' +
          '，'.join(f'n={n}: {ball_cube_ratio(n):.3e}' for n in [10, 50, 100, 200]))

    for d in dims:
        X = rng.standard_normal((N, d))
        h = hub_values(X, k)
        share5 = np.sort(h)[::-1][:max(1, int(0.05 * N))].sum() / h.sum()
        r = np.corrcoef(h, np.linalg.norm(X - X.mean(0), axis=1))[0, 1]
        stats[d] = (h, share5, gini(h), r)
        print(f'[2] d={d:3d}: 平均 Hub={h.mean():.3f}（理论 k={k}），'
              f'最大 Hub={int(h.max())}，基尼={gini(h):.3f}，'
              f'前 5% 点占 kNN 份额={share5:.3f}，'
              f'Hub 与“到均值距离”相关系数={r:+.3f}（应 < 0）')

    # 图 A：体积比随维度坍缩
    ns = np.arange(1, 201)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax.semilogy(ns, [ball_cube_ratio(n) for n in ns], color='#2b6cb0', lw=2)
    ax.set(xlabel='dimension $n$', ylabel='$V_n/2^n$',
           title='(A) Unit ball vs. circumscribed cube')
    ax.grid(alpha=0.3, which='both')
    ax.annotate(f'n=10: {ball_cube_ratio(10):.2e}', (10, ball_cube_ratio(10)),
                textcoords='offset points', xytext=(12, 10), fontsize=9)
    ax.annotate(f'n=100: {ball_cube_ratio(100):.2e}', (100, ball_cube_ratio(100)),
                textcoords='offset points', xytext=(12, 10), fontsize=9)

    # 图 B：Hub 值的“财富集中”曲线（按降序排列，已除以均值 k）
    for d, color in [(2, '#a0aec0'), (10, '#48bb78'), (50, '#ed8936'), (100, '#e53e3e')]:
        h = np.sort(stats[d][0])[::-1] / k
        ax2.semilogy(np.arange(1, N + 1) / N, np.maximum(h, 1e-2),
                     color=color, lw=1.6,
                     label=f'd={d}, Gini={stats[d][2]:.2f}')
    ax2.set(xlabel='fraction of points (sorted by Hub value)',
            ylabel='Hub value / $k$  (log scale)',
            title='(B) Hubness: a few points own most kNN slots')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_00_10_hubness.png', dpi=150, bbox_inches='tight')
    print('[3] 图已保存：fig_00_10_hubness.png')


if __name__ == '__main__':
    main()
