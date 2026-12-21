# -*- coding: utf-8 -*-
"""
DeepSeek V4 的 tid2eid 是怎么来的？

把 Token -> Expert 的静态映射写成一个负载均衡问题：
    x_{i,j} in {0,1},  sum_j x_{i,j}=k,  sum_i p_i x_{i,j} ~ k/n
比较：频率贪心、随机顺序贪心、按剩余预算随机采样、2-gram Hash。

运行：python ch09_tid2eid_hash_routing.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def greedy_tid2eid(p, n, k, order=None):
    """按给定顺序逐 Token 选择当前负载最轻的 k 个 Expert。"""
    m = len(p)
    if order is None:
        order = np.argsort(-p)          # 频率从高到低
    f = np.zeros(n)
    x = np.zeros((m, k), dtype=np.int32)
    for idx in order:
        j = np.argpartition(f, k - 1)[:k]
        f[j] += p[idx] / k
        x[idx] = j
    return x, f


def stochastic_tid2eid(p, n, k, seed=0):
    """按“剩余负载预算”构造概率，随机不放回选 k 个 Expert。"""
    rng = np.random.default_rng(seed)
    m = len(p)
    eps = 1e-6
    f = np.zeros(n)
    x = np.zeros((m, k), dtype=np.int32)
    for i in range(m):
        prob = np.maximum(1.0 / n - f, 0.0)
        if prob.sum() <= 0:
            prob = np.ones(n)
        prob = eps + prob * (1 - n * eps) / prob.sum()
        j = rng.choice(n, k, replace=False, p=prob)
        f[j] += p[i] / k
        x[i] = j
    return x, f


def load_metrics(f, n):
    return f.max() * n - 1.0, f.min() * n - 1.0


def bigram_hash_load(token_ids, n, k, m):
    """2-gram Hash：用 k 个大于 m 的质数，(a*q+b) mod n。"""
    primes = [80021, 80039, 80051, 80071, 80093, 80107]
    f = np.zeros(n)
    a, b = token_ids[:-1], token_ids[1:]
    for q in primes[:k]:
        f[(a * q + b) % n] += 1.0
    f /= f.sum()
    return f


def main():
    rng = np.random.default_rng(0)
    m, n, k = 40000, 128, 4
    p = 1.0 / (10 + np.arange(m))
    p /= p.sum()

    x_g, f_g = greedy_tid2eid(p, n, k)
    max_g, min_g = load_metrics(f_g, n)

    # 随机顺序贪心，重复 5 次取 max_vio 最小者
    best_x, best_f, best_vio = None, None, np.inf
    for seed in range(5):
        order = np.random.default_rng(seed).permutation(m)
        x, f = greedy_tid2eid(p, n, k, order=order)
        vio, _ = load_metrics(f, n)
        if vio < best_vio:
            best_x, best_f, best_vio = x, f, vio

    x_s, f_s = stochastic_tid2eid(p, n, k, seed=1000)
    max_s, min_s = load_metrics(f_s, n)

    # 2-gram Hash：先按 Zipf 采样一条 Token 序列
    seq = rng.choice(m, size=200000, p=p)
    f_h = bigram_hash_load(seq, n, k, m)
    max_h, min_h = load_metrics(f_h, n)

    # 贪心的“成组退化”现象：统计不同激活集合的种数
    sets = x_g[:5000]
    keys = [tuple(sorted(row)) for row in sets]
    uniq, counts = np.unique(keys, return_counts=True)
    order_cnt = np.argsort(-counts)[:8]

    # 1-gram 的极端下界：若 p1 > k/n，则 max_vio >= p1*n/k - 1
    p1s = np.linspace(k / n, 0.5, 200)
    lower_bound = p1s * n / k - 1.0

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.plot(np.sort(f_g) * n - 1.0, 'o-', ms=3, label='频率贪心')
    ax.plot(np.sort(f_s) * n - 1.0, 's--', ms=3, label='随机预算采样')
    ax.axhline(0.0, color='gray', ls=':')
    ax.set_title('Expert 负载相对理想值的偏差')
    ax.set_xlabel('Expert（按负载排序）'); ax.set_ylabel(r'$n f_j-1$'); ax.legend(fontsize=8)

    ax = axes[0, 1]
    names = ['频率贪心', '随机顺序贪心', '随机预算采样', '2-gram Hash']
    maxvios = [max_g, best_vio, max_s, max_h]
    minvios = [min_g, load_metrics(best_f, n)[1], min_s, min_h]
    xx = np.arange(len(names))
    ax.bar(xx - 0.18, maxvios, width=0.36, label='MaxVio')
    ax.bar(xx + 0.18, minvios, width=0.36, label='MinVio')
    ax.set_xticks(xx)
    ax.set_xticklabels(names, rotation=15, fontsize=8)
    ax.set_title('不同 tid2eid 构造方案的均衡指标')
    ax.set_ylabel('Vio'); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.bar(np.arange(len(order_cnt)), counts[order_cnt], color='C2')
    ax.set_xticks(np.arange(len(order_cnt)))
    ax.set_xticklabels([f'集合 {i+1}' for i in range(len(order_cnt))], fontsize=8)
    ax.set_title(f'前 5000 Token 的激活集合分布（共 {len(uniq)} 种）')
    ax.set_xlabel('出现次数最多的 8 种激活集合'); ax.set_ylabel('出现次数')

    ax = axes[1, 1]
    ax.plot(p1s, lower_bound, lw=2, label=r'下界 $p_1 n/k-1$')
    ax.axvline(p[0], color='C3', ls='--',
               label=f'Zipf 的 $p_1$={p[0]:.4f}')
    ax.set_title('单个 Token 频率过高时，1-gram 哈希无解')
    ax.set_xlabel(r'$p_1$'); ax.set_ylabel('可达的最小 MaxVio'); ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_07_09_tid2eid.png', dpi=150)
    print(f'频率贪心    MaxVio={max_g:.4f}, MinVio={min_g:.4f}')
    print(f'随机顺序贪心 MaxVio={best_vio:.4f}')
    print(f'随机预算采样 MaxVio={max_s:.4f}, MinVio={min_s:.4f}')
    print(f'2-gram Hash MaxVio={max_h:.4f}, MinVio={min_h:.4f}')
    print(f'前 5000 Token 的不同激活集合数: {len(uniq)}')
    print('已保存 fig_07_09_tid2eid.png')


if __name__ == '__main__':
    main()
