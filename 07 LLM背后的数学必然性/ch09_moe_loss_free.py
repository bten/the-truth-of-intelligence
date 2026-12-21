# -*- coding: utf-8 -*-
"""
Loss-Free 负载均衡：改分配而不是改打分

数值验证《MoE环游记：3、换个思路来分配》中的核心结论：
  1. 引入输入无关的偏置 b，y = Σ_{i∈argtopk(ρ+b)} ρ_i e_i，只改变分配；
  2. 用 STE 对 F 求梯度，得到 b ← b - γ(F-Q)；
  3. Loss-Free 实际用的 SignSGD 只是它的符号版本，二者同源；
  4. 偏置把"负载均衡"从 LM Loss 的参数中隔离出来，不牺牲打分。

运行：python ch09_moe_loss_free.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def topk_assign(s, k):
    A = np.zeros_like(s)
    idx = np.argsort(-s, axis=1)[:, :k]
    np.put_along_axis(A, idx, 1.0 / k, axis=1)
    return A


def run(mode, gamma=0.2, steps=400, T=2048, n=8, k=2, seed=1):
    """固定 Router 打分分布，只用 b 改变 argtopk 的分配结果。"""
    rng = np.random.default_rng(seed)
    pref = np.array([1.2, 0.9, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1])
    capacity = k * T // n
    b = np.zeros(n)
    tvs, drops, loads = [], [], []
    for _ in range(steps):
        s = rng.normal(size=(T, n)) + pref      # Router 打分本身不变
        A = topk_assign(s + b, k)
        F = A.mean(axis=0)
        tvs.append(0.5 * np.abs(F - 1.0 / n).sum())
        count = (A > 0).sum(axis=0)
        drops.append(np.maximum(count - capacity, 0).sum())
        loads.append(F)
        d = F - 1.0 / n
        if mode == 'sign':
            b -= gamma * np.sign(d)
        elif mode == 'rms':
            b -= gamma * d / np.sqrt((d ** 2).mean())
    return np.array(tvs), np.array(drops), np.array(loads)


def main():
    modes = [('none', 'No balancing', 'gray'),
             ('sign', r'SignSGD  $b\leftarrow b-\gamma\,\mathrm{sign}(F-Q)$', 'tab:red'),
             ('rms', r'RMS  $b\leftarrow b-\gamma\,(F-Q)/\|F-Q\|_{\mathrm{RMS}}$', 'tab:blue')]
    out = {m: run(m) for m, _, _ in modes}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    for m, lab, c in modes:
        ax.plot(out[m][0], label=lab, color=c, lw=1.4)
    ax.set_xlabel('step')
    ax.set_ylabel(r'TV$(F,Q)$')
    ax.set_title('Load imbalance during training')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    for m, lab, c in modes:
        ax.plot(out[m][1], label=m, color=c, lw=1.2)
    ax.set_xlabel('step')
    ax.set_ylabel('dropped tokens per batch')
    ax.set_title('Token drops due to expert capacity')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    w = 0.26
    for j, (m, lab, c) in enumerate(modes):
        ax.bar(np.arange(8) + (j - 1) * w, out[m][2][-20:].mean(axis=0),
               width=w, color=c, label=m)
    ax.axhline(1 / 8, color='k', ls='--', lw=1)
    ax.set_xlabel('expert index')
    ax.set_ylabel('load F_i')
    ax.set_title('Final expert utilization')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_07_09_moe_loss_free.png', dpi=150)

    for m, _, _ in modes:
        tv, dr = out[m][0], out[m][1]
        print(f'{m:5s}: 末段 TV={tv[-20:].mean():.4f}, 波动 std={tv[-50:].std():.4f}, '
              f'平均丢弃 Token={dr[-20:].mean():.0f}')
    print('已保存 fig_07_09_moe_loss_free.png')


if __name__ == '__main__':
    main()
