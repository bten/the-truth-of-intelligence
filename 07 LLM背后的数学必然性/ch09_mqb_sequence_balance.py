# -*- coding: utf-8 -*-
"""
Moving Quantile Balancing（MQB）：用分桶 EMA 实现序列级 Loss-Free 均衡

模拟一段长度 l 的序列，Router 分数带有强局部热点（前几层 MoE 的典型病态）。
比较：
  - 全局 QB / SignSGD：只能保证整段序列均衡；
  - MQB：沿序列做分桶直方图 EMA，逐 Token 估计分位数，实现局部均衡；
  - lambda<1：削弱序列均衡强度，换取更小的干预代价。

运行：python ch09_mqb_sequence_balance.py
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


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def topk_assign(scores, k):
    idx = np.argsort(-scores, axis=1)[:, :k]
    A = np.zeros_like(scores)
    np.put_along_axis(A, idx, 1.0, axis=1)
    return A


def maxvio(assign, n, k):
    load = assign.mean(axis=0)
    return np.max(np.abs(load * n / k - 1.0))


def window_maxvio(assign, n, k, w=128):
    vals = []
    for start in range(0, len(assign) - w + 1, w):
        vals.append(maxvio(assign[start:start + w], n, k))
    return float(np.mean(vals))


def quantile_bias(scores, k):
    n = scores.shape[1]
    return np.quantile(scores, 1.0 - k / n, axis=0)


def qb_assign(scores, k):
    beta = quantile_bias(scores, k)
    return topk_assign(scores - beta, k), beta


def signsgd_assign(scores, k, iters=300, eta=0.2):
    n = scores.shape[1]
    beta = np.zeros(n)
    for _ in range(iters):
        A = topk_assign(scores - beta, k)
        load = A.mean(axis=0)
        beta += eta * np.sign(load - k / n)
    return topk_assign(scores - beta, k), beta


def mqb_bias(scores, k, b=100, gamma=0.99, lam=1.0):
    """逐 Token 的 MQB 偏置：分桶 one-hot 后沿序列做 EMA，再取分位数。"""
    l, n = scores.shape
    q = 1.0 - k / n
    beta = np.zeros((l, n))
    H = np.zeros((n, b))
    idx = np.clip((scores * b).astype(int), 0, b - 1)
    for i in range(l):
        onehot = np.zeros((n, b))
        onehot[np.arange(n), idx[i]] = 1.0
        H = gamma * H + (1.0 - gamma) * onehot
        cdf = np.cumsum(H, axis=1)
        m = np.argmax(cdf >= q, axis=1)
        beta[i] = (m + 0.5) / b
    return lam * beta


def mqb_topk_assign(scores, k, b=100, gamma=0.99, lam=1.0, with_qb=True):
    beta_i = mqb_bias(scores, k, b, gamma, lam)
    corrected = scores - beta_i
    if with_qb:
        beta_g = quantile_bias(corrected, k)
        corrected = corrected - beta_g
    return topk_assign(corrected, k)


def main():
    rng = np.random.default_rng(2026)
    l, n, k = 8192, 16, 4

    # ---------- 构造带局部热点的 Router 分数 ----------
    # 每个 1024 Token 的窗口有一个“热门专家”，模拟前几层 MoE 的局部不平衡
    s_logits = rng.normal(scale=0.7, size=(l, n))
    window = 1024
    for start in range(0, l, window):
        hot = (start // window) % n
        s_logits[start:start + window, hot] += 1.0
    scores = sigmoid(s_logits)

    A_qb, beta_qb = qb_assign(scores, k)
    A_sg, beta_sg = signsgd_assign(scores, k)
    A_mqb = mqb_topk_assign(scores, k, lam=1.0)
    A_mqb03 = mqb_topk_assign(scores, k, lam=0.3)

    methods = {
        '全局 QB': A_qb,
        'SignSGD': A_sg,
        r'MQB $\lambda=1$': A_mqb,
        r'MQB $\lambda=0.3$': A_mqb03,
    }

    # ---------- lambda 扫描：均衡 vs 干预强度 ----------
    lams = np.linspace(0.0, 1.0, 21)
    local_vio, glob_vio, strength = [], [], []
    for lam in lams:
        A = mqb_topk_assign(scores, k, lam=lam)
        local_vio.append(window_maxvio(A, n, k))
        glob_vio.append(maxvio(A, n, k))
        beta_i = mqb_bias(scores, k, lam=lam)
        strength.append(np.mean(np.abs(beta_i)))

    # ---------- 可视化 ----------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    names = list(methods.keys())
    local = [window_maxvio(A, n, k) for A in methods.values()]
    glob = [maxvio(A, n, k) for A in methods.values()]
    x = np.arange(len(names))
    ax.bar(x - 0.18, local, width=0.36, label='窗口内 MaxVio（局部）')
    ax.bar(x + 0.18, glob, width=0.36, label='整段 MaxVio（全局）')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, fontsize=8)
    ax.set_title('局部 vs 全局负载均衡')
    ax.set_ylabel('MaxVio'); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(lams, local_vio, 'o-', label='窗口内 MaxVio')
    ax.plot(lams, glob_vio, 's--', label='整段 MaxVio')
    ax.set_title(r'$\lambda$ 越大，局部越均衡')
    ax.set_xlabel(r'$\lambda$'); ax.set_ylabel('MaxVio'); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(strength, local_vio, 'o-')
    ax.set_title('干预强度 vs 局部均衡（可解释的权衡曲线）')
    ax.set_xlabel(r'平均 $|\lambda\beta_i|$'); ax.set_ylabel('窗口内 MaxVio')

    ax = axes[1, 1]
    # 跟踪“热点 Expert 0”的滑动激活频率：QB 会在局部窗口形成尖峰，MQB 将其削平
    def rolling_load(A, expert, w=128):
        return np.convolve(A[:, expert], np.ones(w) / w, mode='valid')

    ax.plot(rolling_load(A_qb, 0), label='全局 QB')
    ax.plot(rolling_load(A_mqb, 0), label=r'MQB $\lambda=1$')
    ax.plot(rolling_load(A_mqb03, 0), label=r'MQB $\lambda=0.3$')
    ax.axhline(k / n, color='gray', ls=':', label='理想负载 k/n')
    ax.set_title('热点 Expert 0 的滑动激活频率（窗口 128）')
    ax.set_xlabel('Token 位置'); ax.set_ylabel('激活频率'); ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_07_09_mqb.png', dpi=150)
    print('全局 QB  局部/全局 MaxVio:', local[0], glob[0])
    print('SignSGD  局部/全局 MaxVio:', local[1], glob[1])
    print('MQB λ=1  局部/全局 MaxVio:', local[2], glob[2])
    print('MQB λ=.3 局部/全局 MaxVio:', local[3], glob[3])
    print('已保存 fig_07_09_mqb.png')


if __name__ == '__main__':
    main()
