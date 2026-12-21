# -*- coding: utf-8 -*-
"""
均匀分布的反思：Shared Expert 与 Fine-Grained Expert

数值验证《MoE环游记：5、均匀分布的反思》中的核心结论：
  1. Shared Expert 让 s 个 Expert 恒定激活，负载分布必然非均匀；
  2. 比例因子 λ 应使 Shared 与 Routed 的初始化模长一致，可数值模拟得到；
  3. Fine-Grained Expert 让组合数从 C(n,k) 变成 C(2n,2k)，多样性爆炸；
  4. 均匀分布只是并行友好的折中，而非效果上的最优。

运行：python ch09_moe_uniform_reflect.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import comb


def scaling_factor(n, k, s, act='softmax', renorm=False, trials=5000, seed=0):
    """让 Shared（总模长 sqrt(s)）与 Routed 的初始化模长相等，反解 λ。"""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(trials):
        logits = rng.standard_normal(n - s)
        if act == 'softmax':
            z = np.exp(logits - logits.max())
            p = z / z.sum()
        else:
            p = 1.0 / (1.0 + np.exp(-logits))
        p = np.sort(p)[::-1][:k - s]
        if renorm:
            p = p / p.sum()
        vals.append(np.sqrt(s) / np.sqrt(np.sum(p ** 2)))
    return float(np.mean(vals))


def load_distribution(n, s):
    """Shared Expert 恒定激活后，整体的期望负载分布 F。"""
    return np.concatenate([np.full(s, 1.0 / (s + 1)),
                           np.full(n - s, 1.0 / ((s + 1) * (n - s)))])


def main():
    n = 16
    # ---------- 1. 非均匀负载分布 ----------
    tv = {}
    for s in [1, 2, 4]:
        F = load_distribution(n, s)
        tv[s] = 0.5 * np.abs(F - 1.0 / n).sum()

    # ---------- 2. 比例因子 λ ----------
    s_list = [1, 2, 4]
    lam_v2 = [scaling_factor(162, 8, s, 'softmax', False) for s in s_list]
    lam_v3 = [scaling_factor(257, 9, s, 'sigmoid', True) for s in s_list]
    lam_v2_2 = scaling_factor(162, 8, 2, 'softmax', False)
    lam_v3_1 = scaling_factor(257, 9, 1, 'sigmoid', True)

    # ---------- 3. Fine-Grained 的组合数 ----------
    levels = [1, 2, 4]
    logs = [np.log(comb(8 * m, 2 * m)) for m in levels]
    gains = [np.exp(logs[i] - logs[0]) for i in range(len(levels))]

    # ---------- 可视化 ----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    w = 0.26
    for j, s in enumerate([1, 2, 4]):
        ax.bar(np.arange(n) + (j - 1) * w, load_distribution(n, s), width=w,
               label=f's={s} (TV={tv[s]:.2f})')
    ax.axhline(1.0 / n, color='k', ls='--', lw=1, label='uniform')
    ax.set_xlabel('expert index')
    ax.set_ylabel('load F_i')
    ax.set_title('Shared experts force a non-uniform load')
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(s_list, lam_v2, 'o-', label='DeepSeek-V2 config (162, 8)')
    ax.plot(s_list, lam_v3, 's-', label='DeepSeek-V3 config (257, 9)')
    ax.set_yscale('log')
    ax.set_xlabel('number of shared experts s')
    ax.set_ylabel(r'scaling factor $\lambda$')
    ax.set_title('Matching shared/routed init norms')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.bar([str(m) + 'x' for m in levels], logs, color='tab:purple')
    for i, (l, g) in enumerate(zip(logs, gains)):
        ax.text(i, l + 0.5, f'{l:.1f}\n({g:.0f}x)', ha='center', fontsize=9)
    ax.set_ylim(0, max(logs) * 1.35)
    ax.set_xlabel('granularity level (n, k) -> (mn, mk)')
    ax.set_ylabel(r'$\log \binom{mn}{mk}$')
    ax.set_title('Fine-grained experts multiply combinations')

    plt.tight_layout()
    plt.savefig('fig_07_09_moe_uniform_reflect.png', dpi=150)

    print(f'Shared Expert 负载非均匀度: s=2 时 TV={tv[2]:.3f}, s=4 时 TV={tv[4]:.3f}')
    print(f'比例因子 λ: V2(n=162,k=8,s=2)={lam_v2_2:.2f}, '
          f'V3(n=257,k=9,s=1)={lam_v3_1:.2f}')
    print(f'Fine-Grained 组合数: C(8,2)={comb(8,2)}, C(16,4)={comb(16,4)}, '
          f'C(32,8)={comb(32,8)}')
    print(f'相对 1x 的组合数倍数: 2x -> {gains[1]:.0f}, 4x -> {gains[2]:.0f}')
    print('已保存 fig_07_09_moe_uniform_reflect.png')


if __name__ == '__main__':
    main()
