# -*- coding: utf-8 -*-
"""
FSQ：把"四舍五入"当作量化器——它的 STE 恰是分箱平均，而 VQ 的 STE 是凭空捏造
  - FSQ: c = Round[(L-1) sigma(z)]，逐维舍入，码数 K = L^d，无编码表、无辅助 loss
  - VQ : 编码表 K 个中心，argmin 硬指派，STE 假设 dq/dz = I
  - 验证：Round 的有限差分在"一个分箱内"的平均恰等于光滑导数（相对误差 O(h)）
          argmin 的有限差分几乎处处为 0，与 STE 声称的 I 相差 sqrt(2)
  - 对比：同样的 K=25，数据铺满 / 集中于 sigma 的线性区，码利用率与量化 MSE

参考：苏剑林《简单得令人尴尬的FSQ："四舍五入"超越了VQ-VAE》
      https://spaces.ac.cn/archives/9826

运行：python ch10_fsq.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fsq(z, L):
    """返回归一化码值 c/(L-1) ∈ {0,1/(L-1),...,1}。"""
    return np.round((L - 1) * sigmoid(z)) / (L - 1)


def vq_fit(s, K=25, iters=60, rng=None):
    """Lloyd 迭代：让 K 个中心适配数据（等价于把编码表训到最优）。"""
    e = s[rng.choice(len(s), K, replace=False)].copy()
    for _ in range(iters):
        d = ((s[:, None, :] - e[None, :, :]) ** 2).sum(-1)
        k = d.argmin(1)
        for j in range(K):
            m = k == j
            if m.any():
                e[j] = s[m].mean(0)
    d = ((s[:, None, :] - e[None, :, :]) ** 2).sum(-1)
    k = d.argmin(1)
    return e, k


def main():
    rng = np.random.default_rng(0)

    # ---------- 1. 码数 K = L^d ----------
    print('码数对照：')
    for L, d in [(5, 2), (8, 2), (8, 3), (5, 4)]:
        print('  L=%d, d=%d -> K=L^d=%d' % (L, d, L ** d))
    print('  反过来，要对齐 K=1000 的编码表，L=5 时维度只能取 d=log_5 K=%.2f，即 d=5（K=3125）'
          % (np.log(1000) / np.log(5)))

    # ---------- 2. FSQ 的 STE 是分箱平均 ----------
    L, h = 5, 0.02                                 # h 取得比格宽小一个量级：割线仍是"跨一格"
    zz = rng.uniform(-3, 3, 400000)
    u = (L - 1) * sigmoid(zz)
    sec = (np.round((L - 1) * sigmoid(zz + h)) - np.round(u)) / h
    der = (L - 1) * sigmoid(zz) * (1 - sigmoid(zz))
    errs = []
    for j in range(1, L - 1):                      # 第 j 个格子是 u∈[j-0.5, j+0.5)
        m = (u >= j - 0.5) & (u < j + 0.5)
        errs.append(abs(sec[m].mean() - der[m].mean()) / der[m].mean())
    print('FSQ：各格子内平均割线斜率与光滑导数的最大相对误差 %.3e' % max(errs))

    # ---------- 3. VQ 的 STE 与距离无关 ----------
    K = 25
    s2 = rng.uniform(-1, 1, (400000, 2))
    e0 = rng.uniform(-1, 1, (K, 2))
    d2 = ((s2[:, None, :] - e0[None]) ** 2).sum(-1)
    k = d2.argmin(1)
    g_ste = np.ones_like(s2)                       # STE 把 dq/dz 当成 I，逐点恒定
    dist = np.sqrt(d2[np.arange(len(s2)), k])
    print('VQ：同一格内 STE 梯度模长的标准差 %.1e（恒为 sqrt(2)），'
          '而到中心的距离在 %.3f~%.3f 间变化（标准差 %.3f）'
          % (g_ste.std(0).mean(), dist.min(), dist.max(), dist.std()))

    # FSQ 的 STE 梯度在格子内部随位置变化，不是常数
    ratios = []
    for j in range(1, L - 1):
        dd = der[(u >= j - 0.5) & (u < j + 0.5)]
        ratios.append(dd.max() / dd.min())
    print('FSQ：同一格内 STE 梯度最大/最小之比 %s（梯度带着位置信息）'
          % ', '.join('%.2f' % r for r in ratios))

    # ---------- 4. 两种数据尺度下的码利用率与量化误差 ----------
    results = {}
    for name, lo, hi in [('铺满', -2.5, 2.5), ('集中', -0.4, 0.4)]:
        z = rng.uniform(lo, hi, (20000, 2))
        s = sigmoid(z)
        v = fsq(z, 5)
        mse_f = ((v - s) ** 2).sum(1).mean()
        use_f = len(np.unique(v, axis=0))
        ev, kv = vq_fit(s, K=K, rng=rng)
        mse_v = ((ev[kv] - s) ** 2).sum(1).mean()
        use_v = len(np.unique(kv))
        results[name] = (mse_f, use_f, mse_v, use_v, s, v, ev)
        print('%s：FSQ 利用率 %2d/%d、MSE %.6f；VQ 利用率 %2d/%d、MSE %.6f'
              % (name, use_f, K, mse_f, use_v, K, mse_v))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    for ax, name in zip(axes[:2], ['铺满', '集中']):
        _, _, _, _, s, v, ev = results[name]
        ax.scatter(s[:, 0], s[:, 1], s=2, c='0.6', alpha=0.35, label='特征 s=sigma(z)')
        ax.scatter(ev[:, 0], ev[:, 1], s=60, marker='x', c='tab:red', label='VQ 中心')
        g = np.linspace(0, 1, 5)
        for x in g:
            ax.axvline(x, color='tab:blue', lw=0.7, ls=':')
            ax.axhline(x, color='tab:blue', lw=0.7, ls=':')
        ax.set_title('%s数据：FSQ 用 %d/25 个格子，VQ 用 %d/25 个中心'
                     % (name, len(np.unique(v, axis=0)), len(np.unique(ev, axis=0))),
                     fontsize=10)
        ax.set_xlabel('s1'); ax.set_ylabel('s2')
        ax.legend(fontsize=8, loc='upper left'); ax.set_aspect('equal')

    names = ['铺满', '集中']
    mf = [results[n][0] for n in names]
    mv = [results[n][2] for n in names]
    xx = np.arange(2)
    axes[2].bar(xx - 0.18, mf, 0.36, label='FSQ', color='tab:blue')
    axes[2].bar(xx + 0.18, mv, 0.36, label='VQ (Lloyd)', color='tab:red')
    axes[2].set_xticks(xx); axes[2].set_xticklabels(names)
    axes[2].set_ylabel('归一化空间量化 MSE')
    axes[2].set_title('K 相同时 FSQ 的表示能力更弱')
    axes[2].set_yscale('log')
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%.0e' % v))
    axes[2].legend(fontsize=9); axes[2].grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('fig_05_10_fsq.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
