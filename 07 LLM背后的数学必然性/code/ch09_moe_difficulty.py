# -*- coding: utf-8 -*-
"""
难处多投入：用 Bias 自由度做难度自适应

数值验证《MoE环游记：4、难处应当多投入》中的核心结论：
  1. 把 Top-k 换成 argwhere(ρ+b>0)，每个 Token 激活的 Expert 数变成动态的；
  2. b 的零均值约束（冗余自由度）被用来做"预算控制"；
  3. 在平均预算固定的前提下，困难 Token 自动获得更多 Expert；
  4. 这套机制只改分配，不改 Router 打分，也不引入额外损失权重。

运行：python ch09_moe_difficulty.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def run(target_k, T=4000, n=16, steps=200, gamma=0.02, seed=3):
    """难度 d 越大，Router 分数整体越高，于是越过阈值的 Expert 越多。"""
    rng = np.random.default_rng(seed)
    difficulty = rng.uniform(0.2, 1.8, size=T)
    b, mean_counts, tail_counts = -0.5, [], []
    for _ in range(steps):
        rho = sigmoid(1.5 * (difficulty[:, None] - 1) + 0.7 * rng.normal(size=(T, n)))
        count = (rho + b > 0).sum(axis=1)
        mean_counts.append(count.mean())
        if len(mean_counts) > steps - 10:
            tail_counts.append(count)
        # 预算控制：平均预算大于 k 就整体调小 b，反之调大
        b -= gamma * np.sign(count.mean() - target_k)
    return np.array(mean_counts), np.concatenate(tail_counts), difficulty, b


def main():
    targets = [2, 4, 6, 8]
    results = {k: run(k) for k in targets}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    for k in targets:
        ax.plot(results[k][0], label=f'target k={k}')
        ax.axhline(k, color='gray', ls=':', lw=1)
    ax.set_xlabel('step')
    ax.set_ylabel('mean #active experts')
    ax.set_title('Budget control via the redundant bias freedom')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    c4 = results[4][1]
    ax.hist(c4, bins=np.arange(-0.5, 17.5, 1), color='tab:blue', alpha=0.8)
    ax.axvline(c4.mean(), color='tab:red', ls='--', label=f'mean = {c4.mean():.2f}')
    ax.axvline(4, color='k', ls=':', label='target k=4')
    ax.set_xlabel('#active experts per token')
    ax.set_ylabel('#tokens (last 10 steps)')
    ax.set_title('Dynamic expert count (k target = 4)')
    ax.legend(fontsize=8)

    ax = axes[2]
    diff = np.tile(results[4][2], 10)
    ax.scatter(diff, c4, s=4, alpha=0.25, color='tab:green')
    corr = np.corrcoef(diff, c4)[0, 1]
    ax.set_xlabel('token difficulty d')
    ax.set_ylabel('#active experts')
    ax.set_title(f'Harder tokens get more experts (corr = {corr:.2f})')

    plt.tight_layout()
    plt.savefig('fig_07_09_moe_difficulty.png', dpi=150)

    for k in targets:
        m, c, _, b = results[k]
        print(f'target k={k}: 末端平均激活数 {m[-20:].mean():.2f}, '
              f'实际均值 {c.mean():.2f}, bias b={b:.3f}')
    print(f'k=4 时难易度与激活数的相关系数: {corr:.4f}')
    print('已保存 fig_07_09_moe_difficulty.png')


if __name__ == '__main__':
    main()
