"""
Johnson-Lindenstrauss 引理（理论篇）：单位模、正交性与成功概率
参考：苏剑林《让人惊叹的Johnson-Lindenstrauss引理：理论篇》
      https://spaces.ac.cn/archives/8679

要点：
1. 单位模引理：u ~ N(0, 1/n)^n，则
       P(| ||u||^2 - 1 | >= eps) <= 2 exp(-eps^2 n / 8).
2. 正交性引理：u,v 独立同分布，则
       P(| <u,v> | >= eps) <= 4 exp(-eps^2 n / 8).
3. JL 引理：v_1,...,v_N ∈ R^m，n > 24 log N / eps^2，A ~ N(0,1/n)^{n x m}，
   则以至少 1 - 1/N 的概率，对所有 i != j 有
       (1-eps) ||v_i-v_j||^2 <= ||Av_i-Av_j||^2 <= (1+eps) ||v_i-v_j||^2.
   证明只需把 A(v_i-v_j)/||v_i-v_j|| 看成单位模引理中的 u，
   再用联合界 2 * C(N,2) * exp(-eps^2 n/8)。

本脚本对比经验尾概率与上述指数界，并画出 JL 保证概率随 n 的变化，
同时用随机投影实验检验“界很保守”这一事实。
"""

import numpy as np
from scipy.spatial.distance import pdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    rng = np.random.default_rng(8679)

    # ---------- (A) 单位模与正交性：经验尾概率 vs 理论界 ----------
    eps = 0.2
    S = 20000
    ns = np.arange(10, 401, 10)
    emp_norm, emp_orth = [], []
    for n in ns:
        u = rng.standard_normal((S, n)) / np.sqrt(n)
        v = rng.standard_normal((S, n)) / np.sqrt(n)
        emp_norm.append(np.mean(np.abs(np.sum(u ** 2, axis=1) - 1.0) >= eps))
        emp_orth.append(np.mean(np.abs(np.sum(u * v, axis=1)) >= eps))
    emp_norm, emp_orth = np.array(emp_norm), np.array(emp_orth)
    bound_norm = 2.0 * np.exp(-eps ** 2 * ns / 8.0)
    bound_orth = 4.0 * np.exp(-eps ** 2 * ns / 8.0)

    i100 = int(np.where(ns == 100)[0][0])
    print(f'[1] eps={eps}, n=100：单位模经验尾概率={emp_norm[i100]:.4f}，'
          f'界={bound_norm[i100]:.4f}；正交经验={emp_orth[i100]:.4f}，'
          f'界={bound_orth[i100]:.4f}')
    print(f'    n=400：单位模经验={emp_norm[-1]:.4f}，界={bound_norm[-1]:.4f}；'
          f'正交经验={emp_orth[-1]:.4f}，界={bound_orth[-1]:.4f}')

    # ---------- (B) JL 保证概率与经验成功率 ----------
    N, m = 200, 1000
    epss = [0.3, 0.5, 0.7]
    n_grid = np.arange(50, 1601, 10)
    n_star = {e: 24.0 * np.log(N) / e ** 2 for e in epss}
    print(f'[2] N={N}：24 lnN/eps^2 给出 n* = '
          + '，'.join(f'eps={e}: {n_star[e]:.0f}' for e in epss)
          + f'，此时保证概率 1-1/N={1 - 1 / N:.4f}')

    X = rng.standard_normal((N, m))
    d2_true = pdist(X, 'sqeuclidean')
    trial_ns = np.array([100, 200, 300, 400, 600, 800])
    success = []
    trials = 40
    for n in trial_ns:
        ok = 0
        for _ in range(trials):
            A = rng.standard_normal((n, m)) / np.sqrt(n)
            d2 = pdist(X @ A.T, 'sqeuclidean')
            if np.max(np.abs(d2 / d2_true - 1.0)) <= 0.5:
                ok += 1
        success.append(ok / trials)
    print(f'[3] 经验成功率（N={N}, eps=0.5）：' +
          '，'.join(f'n={n}: {s:.2f}' for n, s in zip(trial_ns, success)))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    ax.semilogy(ns, np.maximum(emp_norm, 1e-5), 'o', ms=3, color='#2b6cb0',
                label='empirical $\\|u\\|^2$ tail')
    ax.semilogy(ns, np.minimum(bound_norm, 1.0), '-', color='#2b6cb0', lw=1.2,
                label='$2e^{-\\varepsilon^2 n/8}$')
    ax.semilogy(ns, np.maximum(emp_orth, 1e-5), 's', ms=3, color='#e53e3e',
                label='empirical $|\\langle u,v\\rangle|$ tail')
    ax.semilogy(ns, np.minimum(bound_orth, 1.0), '-', color='#e53e3e', lw=1.2,
                label='$4e^{-\\varepsilon^2 n/8}$')
    ax.set(xlabel='dimension $n$', ylabel='tail probability',
           title=f'(A) Unit-norm & orthogonality lemmas, $\\varepsilon={eps}$')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    for e, color in zip(epss, ['#e53e3e', '#ed8936', '#48bb78']):
        prob = np.maximum(0.0, 1.0 - N * (N - 1) * np.exp(-e ** 2 * n_grid / 8.0))
        ax2.plot(n_grid, prob, color=color, lw=1.8,
                 label=f'$\\varepsilon={e}$, $n^*={n_star[e]:.0f}$')
        ax2.axvline(n_star[e], color=color, ls=':', lw=1.0)
    ax2.plot(trial_ns, success, 'k*', ms=9,
             label='empirical success ($\\varepsilon=0.5$)')
    ax2.set(xlabel='target dimension $n$', ylabel='success probability',
           title=(r'(B) JL guarantee $1-N(N-1)e^{-\varepsilon^2 n/8}$, '
                  + f'$N={N}$'),
           ylim=(-0.05, 1.05))
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_00_10_jl_theory.png', dpi=150, bbox_inches='tight')
    print('[4] 图已保存：fig_00_10_jl_theory.png')


if __name__ == '__main__':
    main()
