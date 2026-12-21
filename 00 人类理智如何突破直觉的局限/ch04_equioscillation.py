"""
等值振荡定理：最优多项式逼近的充要条件 —— 数值验证
参考：苏剑林《等值振荡定理：最优多项式逼近的充要条件》
      https://spaces.ac.cn/archives/10972

要点：
1. ∞-范数不可导，但方向导数为
       D_f[‖f‖∞, g] = max_{x∈argmax|f|} sign(f(x)) g(x).
2. Kolmogorov 判据：f* 是 g 在子空间 S 中的最优逼近，当且仅当
       D_{f*}[‖f*-g‖∞, h] ≥ 0,  ∀h∈S.
3. 取 S=Π_n，f* 最优 ⇔ 存在 a≤x_0<…<x_{n+1}≤b 与 σ∈{0,1}，使
       f*(x_k)-g(x_k) = (-1)^{k+σ} ‖f*-g‖∞，且最优多项式唯一。

本脚本以 g=e^x、区间 [-1,1] 为例：用 LP 求离散 minimax，在密网格上
核验极值个数与等值性、符号交替、Kolmogorov 判据，并与 Taylor 对比。
"""

import math
import numpy as np
from scipy.optimize import linprog
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def minimax_fit(g, a, b, n, m=8001):
    """min t s.t. |p(x_i)-g(x_i)| ≤ t，返回多项式系数与 t。"""
    x = np.linspace(a, b, m)
    V = np.vander(x, n + 1, increasing=True)
    A = np.vstack([np.c_[V, -np.ones(m)], np.c_[-V, -np.ones(m)]])
    res = linprog(np.r_[np.zeros(n + 1), 1.0], A_ub=A, b_ub=np.r_[g(x), -g(x)],
                  bounds=[(None, None)] * (n + 1) + [(0, None)], method='highs')
    return res.x[:-1], res.x[-1]


def pval(c, x):
    return np.polynomial.polynomial.polyval(x, c)


def extreme_points(x, e, thr):
    """|e| 的局部极大值点（含端点，只保留超过 thr 的）。"""
    ae = np.abs(e)
    idx = [0] if ae[0] >= ae[1] and ae[0] >= thr else []
    idx += (np.where((ae[1:-1] >= ae[:-2]) & (ae[1:-1] >= ae[2:])
                     & (ae[1:-1] >= thr))[0] + 1).tolist()
    if ae[-1] >= ae[-2] and ae[-1] >= thr:
        idx.append(len(x) - 1)
    return np.array(idx, dtype=int)


def main():
    a, b, n, g = -1.0, 1.0, 4, np.exp
    c, E = minimax_fit(g, a, b, n)
    xf = np.linspace(a, b, 200001)
    ef = pval(c, xf) - g(xf)
    idx = extreme_points(xf, ef, thr=0.5 * E)
    xe, ee = xf[idx], ef[idx]
    alternate = bool(np.all(np.sign(ee[1:]) * np.sign(ee[:-1]) < 0))
    print(f'[1] n={n}, g=e^x, [-1,1]：LP 最优误差 E={E:.10e}')
    print(f'    极值点 {len(xe)} 个（理论 ≥n+2={n + 2}），符号交替={alternate}，'
          f'||e|-E| 最大偏差 {np.max(np.abs(np.abs(ee) - E)):.2e}')

    rng = np.random.default_rng(972)
    H = rng.standard_normal((3000, n + 1))
    Hv = np.polynomial.polynomial.polyval(xe[:, None], H.T)
    kolm = (np.sign(ee)[:, None] * Hv).max(axis=0).min()
    print(f'[2] Kolmogorov 判据：3000 个随机 h∈Π_{n} 上 max sign·h 的最小值 '
          f'{kolm:.2e}（应 ≥0）')

    taylor = np.array([1.0 / math.factorial(k) for k in range(n + 1)])
    E_taylor = np.max(np.abs(pval(taylor, xf) - g(xf)))
    print(f'[3] 同为 {n} 次：minimax E={E:.6e}，Taylor E={E_taylor:.6e}，'
          f'比值 {E_taylor / E:.1f}')

    counts = []
    for k in range(1, 7):
        ck, Ek = minimax_fit(g, a, b, k)
        counts.append(len(extreme_points(xf, pval(ck, xf) - g(xf), 0.5 * Ek)))
    print(f'[4] n=1..6 的极值点数 {counts}（理论 {list(range(3, 9))}）')

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    xs = slice(None, None, 200)
    ax.plot(xf[xs], g(xf[xs]), color='#2b6cb0', lw=1.8, label='$g(x)=e^x$')
    ax.plot(xf[xs], pval(c, xf[xs]), color='#e53e3e', lw=1.6,
            label=f'minimax $p^*(x)$, deg {n}')
    ax.fill_between(xf[xs], pval(c, xf[xs]) - E, pval(c, xf[xs]) + E,
                    color='#e53e3e', alpha=0.12, label='$\\pm E$ band')
    ax.set(xlabel='$x$', ylabel='$y$', title='(A) Minimax fit of $e^x$')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax2.plot(xf[xs], ef[xs], color='#2b6cb0', lw=1.5, label='minimax error')
    ax2.plot(xf[xs], pval(taylor, xf[xs]) - g(xf[xs]), color='#ed8936',
             lw=1.2, ls='--', label='Taylor error')
    ax2.axhline(E, color='r', ls=':', lw=1.0)
    ax2.axhline(-E, color='r', ls=':', lw=1.0, label='$\\pm E$')
    ax2.plot(xe, ee, 'o', color='k', ms=4, label='extremal points')
    ax2.set(xlabel='$x$', ylabel='error',
            title='(B) Equioscillation: $\\pm E$ alternates')
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_00_04_equioscillation.png', dpi=150, bbox_inches='tight')
    print('图已保存：fig_00_04_equioscillation.png')


if __name__ == '__main__':
    main()
