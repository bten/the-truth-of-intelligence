"""
Lookahead 的双时间尺度与 LazyOptimizer 的稀疏等价边界 —— 数值验证
参考：苏剑林《Keras实现两个优化器：Lookahead和LazyOptimizer》 https://spaces.ac.cn/archives/6869

Lookahead 每 k 步做一次慢更新 Θ←Θ+α(θ-Θ)。把快权重记作 θ_t，
慢权重就是快权重端点的指数滑动平均（EMA）：
    Θ_m = (1-α)^m Θ_0 + α Σ_{j=1}^m (1-α)^{m-j} θ_{jk}.
它对快轨迹做低通滤波：斜率不变，但滞后 k(1-α)/α 个快步；白噪声方差
被压到 α/(2-α)。LazyOptimizer 只更新本步梯度非零的 embedding 行；
这与“零梯度步”严格等价，仅当优化器对零梯度是恒等映射时成立。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B1, B2, EPS = 0.9, 0.999, 1e-8


def ema_stats(k=5, alpha=0.5, v=0.02, m=200, theta0=0.0, Theta0=1.0):
    Theta = np.empty(m + 1)
    Theta[0] = Theta0
    for j in range(1, m + 1):
        fast = theta0 + v * (j * k)
        Theta[j] = Theta[j - 1] + alpha * (fast - Theta[j - 1])
    if m > 100:
        slope = np.polyfit(np.arange(100, m + 1), Theta[100:], 1)[0]
    else:
        slope = np.nan
    lag = (theta0 + v * m * k - Theta[m]) / v if v else 0.0
    return Theta, slope, lag


def noise_ratio(alpha, M=200000, m=100, seed=2025):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((M, m))
    w = alpha * (1.0 - alpha) ** np.arange(m - 1, -1, -1)
    return (e @ w).var()


def adam_step(theta, m, v, g, t, wd=0.0):
    m = B1 * m + (1 - B1) * g
    v = B2 * v + (1 - B2) * g * g
    mh, vh = m / (1 - B1 ** t), v / (1 - B2 ** t)
    theta = theta - 0.01 * mh / (np.sqrt(vh) + EPS)
    if wd:
        theta = theta - 0.01 * wd * theta
    return theta, m, v


def lazy_vs_dense(n, wd=0.0, m0=0.5, v0=0.25, theta0=1.0):
    """dense 走 n 个零梯度步再走 1 个真梯度步；lazy 跳过前 n 步。"""
    td, tl = 0, 0
    thd, thl = theta0, theta0
    md, vd = m0, v0
    ml, vl = m0, v0
    for _ in range(n):
        td += 1
        thd, md, vd = adam_step(thd, md, vd, 0.0, td, wd)
    tl += 1
    thl, ml, vl = adam_step(thl, ml, vl, 1.0, tl, wd)
    td += 1
    thd, md, vd = adam_step(thd, md, vd, 1.0, td, wd)
    return thd, thl


def momentum_drift(n, beta=0.9, eta=0.01, v0=0.5):
    """带动量 SGD：dense 在 n 个零梯度步上仍按 β 衰减的动量走。"""
    thd, thl = 1.0, 1.0
    vd, vl = v0, v0
    for _ in range(n):
        vd = beta * vd
        thd = thd - eta * vd
    vl = beta * vl
    thl = thl - eta * vl
    return thd, thl


def main():
    # [1] 斜率与滞后
    Theta, slope, lag = ema_stats()
    print(f'[1] Lookahead(k=5,α=0.5)：慢权重斜率 {slope:.6f}（=kv={5 * 0.02:.6f}），'
          f'滞后 {lag:.6f} 个快步（理论 {5 * 0.5 / 0.5:.1f}）')

    # [2] 初值残余
    alpha, m = 0.3, 20
    Theta2, _, _ = ema_stats(k=5, alpha=alpha, m=m, v=0.0,
                             theta0=0.0, Theta0=1.0)
    print(f'[2] 初值残余：α=0.3,m=20 时 Θ_20={Theta2[m]:.6e}，'
          f'Θ_20/(1-α)^20={Theta2[m] / (1 - alpha) ** m:.6f}')

    # [3] 噪声方差比
    alphas = [0.3, 0.5, 0.7]
    ratios = [noise_ratio(a) for a in alphas]
    print('[3] 白噪声方差比 α/(2-α)：'
          + '/'.join(f'{a:.1f}→{r:.6f}' for a, r in zip(alphas, ratios))
          + '（理论 ' + '/'.join(f'{a / (2 - a):.6f}' for a in alphas) + '）')

    # [4] Lazy vs dense Adam / AdamW
    ns = [1, 5, 10, 20]
    diffs = []
    for n in ns:
        a, b = lazy_vs_dense(n, wd=0.0)
        diffs.append(abs(a - b))
    diffs_wd = []
    for n in ns:
        a, b = lazy_vs_dense(n, wd=0.1)
        diffs_wd.append(abs(a - b))
    print('[4] Lazy 与 dense 的 |Δθ|：Adam '
          + '/'.join(f'n={n}:{d:.6f}' for n, d in zip(ns, diffs))
          + '；AdamW(λ=0.1) '
          + '/'.join(f'n={n}:{d:.6f}' for n, d in zip(ns, diffs_wd)))

    # [5] 动量 SGD 的漂移与 AdamW 的衰减因子
    a, b = momentum_drift(10)
    print(f'[5] 动量 SGD：n=10 时 dense/lazy 差 {abs(a - b):.6f}；'
          f'AdamW 衰减因子 (1-ηλ)^10={((1 - 0.01 * 0.1) ** 10):.6f}')

    # 图
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.plot(Theta, color='#e53e3e', label='slow $\\Theta_m$')
    ax.plot(np.arange(0, 201) * 5, 0.02 * np.arange(0, 201),
            'k--', lw=1, label='fast $\\theta_{jk}$')
    ax.set_xlabel('fast step'); ax.set_ylabel('weight')
    ax.set_title('(A) Slow EMA lags, same slope', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    aa = np.linspace(0.05, 0.95, 100)
    ax.plot(aa, aa / (2 - aa), color='#2b6cb0', label='$\\alpha/(2-\\alpha)$')
    ax.scatter(alphas, ratios, color='#e53e3e', zorder=3, label='Monte Carlo')
    ax.set_xlabel('$\\alpha$'); ax.set_ylabel('variance ratio')
    ax.set_title('(B) Slow EMA suppresses white noise', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(ns, diffs, 'o-', color='#2b6cb0', label='Adam')
    ax.plot(ns, diffs_wd, 's-', color='#e53e3e', label='AdamW $\\lambda=0.1$')
    ax.set_xlabel('skipped steps $n$'); ax.set_ylabel('$|\\theta_{dense}-\\theta_{lazy}|$')
    ax.set_title('(C) Lazy is not free: drift grows with $n$', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    nn = np.arange(0, 101)
    for wd, col in [(0.01, '#38a169'), (0.1, '#e53e3e'), (0.5, '#805ad5')]:
        ax.plot(nn, 1 - (1 - 0.01 * wd) ** nn, color=col,
                label=f'$\\lambda={wd}$')
    ax.set_xlabel('skipped steps $n$'); ax.set_ylabel('$1-(1-\\eta\\lambda)^n$')
    ax.set_title('(D) AdamW decay missed by lazy updates', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_lookahead_lazy.png', dpi=150, bbox_inches='tight')
    print('图已保存：fig_05_06_lookahead_lazy.png')


if __name__ == '__main__':
    main()
