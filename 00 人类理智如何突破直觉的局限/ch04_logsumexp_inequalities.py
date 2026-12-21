"""
logsumexp 的几个不等式：上下界、温度极限、Lipschitz 与凸性
参考：苏剑林《logsumexp运算的几个不等式》
      https://spaces.ac.cn/archives/9070

记 lse(x) = log sum_i exp(x_i)，x_max = max_i x_i，x_bar = mean(x)。
1. 基本界：x_max < lse(x) <= x_max + log n；
2. 温度形式：x_max < tau * lse(x/tau) <= x_max + tau log n，tau -> 0 时趋于 max；
3. 平均界（Jensen）：lse(x) >= x_bar + log n；
4. 加权界（Holder）：lse(x) >= sum_i p_i x_i - log sum_i p_i^2，
   极限形式 lse(x) >= sum_i p_i x_i - sum_i p_i log p_i（即 KL 散度 >= 0）；
5. Lipschitz：|lse(x) - lse(y)| <= ||x-y||_infty；
6. 凸性：lse(t x + (1-t) y) <= t lse(x) + (1-t) lse(y)。

本脚本逐条做数值核验，并画出“温度 -> 0 时 lse 逼近 max”的收敛曲线，
以及 Lipschitz 比值的经验分布。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def lse(x, axis=-1):
    """数值稳定的 logsumexp。"""
    x = np.asarray(x, dtype=float)
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def main():
    rng = np.random.default_rng(9070)

    # ---------- 基本界与平均界 ----------
    n = 10
    x = 2.0 * rng.standard_normal(n)
    xmax, xbar, l = x.max(), x.mean(), lse(x)
    print(f'[1] n={n}: max={xmax:.4f}, lse={l:.4f}, 上界=max+ln n={xmax + np.log(n):.4f}，'
          f'lse-max={l - xmax:.4f}（< ln n={np.log(n):.4f}）')
    print(f'    平均界：lse-(mean+ln n)={l - (xbar + np.log(n)):.4f}（应 >= 0）')

    # 大样本核验基本界与 Jensen 界
    Xs = 2.0 * rng.standard_normal((5000, n))
    ls = lse(Xs)
    slack_up = (Xs.max(1) + np.log(n) - ls).min()
    slack_jensen = (ls - (Xs.mean(1) + np.log(n))).min()
    print(f'[2] 5000 组随机 x：上界最小余量={slack_up:.2e}，'
          f'Jensen 界最小余量={slack_jensen:.2e}（两者应 >= 0）')

    # ---------- 加权 Holder 界与 KL 形式 ----------
    p = rng.random(n)
    p /= p.sum()
    holder = p @ x - np.log(np.sum(p ** 2))
    kl_form = p @ x - np.sum(p * np.log(p))
    print(f'[3] 加权界：lse={l:.4f}，Holder 下界={holder:.4f}，'
          f'KL 形式下界={kl_form:.4f}，KL(p||softmax(x))={l - kl_form:.4f} (>=0)')

    # ---------- 温度极限 ----------
    n_temp = 1000
    xt = rng.standard_normal(n_temp)
    taus = np.logspace(-3, 1, 120)
    gaps = np.array([tau * lse(xt / tau) - xt.max() for tau in taus])
    bound = taus * np.log(n_temp)
    i01 = int(np.argmin(np.abs(taus - 0.1)))
    gap_tiny = f'{gaps[0]:.2e}' if gaps[0] > 1e-15 else '<1e-15'
    print(f'[4] 温度极限（n={n_temp}）：tau=1 时 gap={gaps[np.argmin(np.abs(taus - 1.0))]:.4f}，'
          f'tau=0.1 时 gap={gaps[i01]:.4f}，tau=0.001 时 gap={gap_tiny}；'
          f'上界 tau*ln n 在 tau=0.1 时为 {bound[i01]:.4f}')

    # ---------- Lipschitz 与凸性 ----------
    pairs = 20000
    X1 = 2.0 * rng.standard_normal((pairs, n))
    X2 = 2.0 * rng.standard_normal((pairs, n))
    ratio = np.abs(lse(X1) - lse(X2)) / np.max(np.abs(X1 - X2), axis=1)
    print(f'[5] Lipschitz：20000 组随机 (x,y) 上 |lse(x)-lse(y)|/||x-y||_inf 的最大值='
          f'{ratio.max():.6f}（应 <= 1）')

    t = rng.random()
    viol = lse(t * X1 + (1 - t) * X2) - (t * lse(X1) + (1 - t) * lse(X2))
    print(f'[6] 凸性：随机 t={t:.3f} 下 lse 的凸性违反量最大值={viol.max():.2e}（应 <= 0）')

    # ---------- 图 ----------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.9))

    ax.loglog(taus, np.maximum(gaps, 1e-16), color='#2b6cb0', lw=2,
              label='$\\tau\\,\\mathrm{lse}(x/\\tau)-\\max_i x_i$')
    ax.loglog(taus, bound, '--', color='#e53e3e', lw=1.2,
              label='upper bound $\\tau\\ln n$')
    ax.axvline(0.1, color='#718096', ls=':', lw=1.0)
    ax.set(xlabel='temperature $\\tau$', ylabel='gap to $\\max$',
           title=f'(A) $\\tau\\to0$: lse recovers max, $n={n_temp}$')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax2.hist(ratio, bins=60, color='#48bb78', alpha=0.75,
             edgecolor='white', density=True)
    ax2.axvline(1.0, color='#e53e3e', ls='--', lw=1.5,
                label='Lipschitz bound $=1$')
    ax2.set(xlabel='$|\\mathrm{lse}(x)-\\mathrm{lse}(y)|\\,/\\,\\|x-y\\|_\\infty$',
            ylabel='density', title=f'(B) lse is 1-Lipschitz in $\\ell_\\infty$')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_00_04_logsumexp_inequalities.png', dpi=150, bbox_inches='tight')
    print('[7] 图已保存：fig_00_04_logsumexp_inequalities.png')


if __name__ == '__main__':
    main()
