# -*- coding: utf-8 -*-
"""
MoE 负载均衡：Aux Loss 的得与失

验证：Aux Loss = F·P；STE 替换 F 后其梯度严格等于 ∇(F·P)；
它能压低负载不均衡度，代价是 LM Loss 上升，权重 α 是不可消除的权衡。

运行：python ch09_moe_aux_loss.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)

def top1_assign(S):
    A = np.zeros_like(S)
    A[np.arange(len(S)), np.argmax(S, axis=1)] = 1.0
    return A

def train(alpha, T=800, n=8, clusters=4, steps=400, lr=2.0, seed=0):
    """4 个簇的合成任务：没有 Aux Loss 时 4 个 Expert 永远闲置。"""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, clusters, size=T)
    X = np.eye(clusters)[label] + 0.3 * rng.normal(size=(T, clusters))
    W = 0.3 * rng.normal(size=(clusters, n))
    for _ in range(steps):
        S = X @ W
        P = softmax(S)
        Y = 0.85 * np.eye(n)[label] + 0.15 / n      # 轻微标签平滑
        dCE = (P - Y) / T
        F = top1_assign(S).mean(axis=0)
        # ∇_S (F·P) = (1/T) p_j (F_j - Σ_i F_i p_i)
        dAux = (1.0 / T) * P * (F[None, :] - (P * F[None, :]).sum(axis=1, keepdims=True))
        W -= lr * (X.T @ (dCE + alpha * dAux))
    S = X @ W
    P = softmax(S)
    F = top1_assign(S).mean(axis=0)
    return 0.5 * np.abs(F - 1.0 / n).sum(), -np.mean(np.log(P[np.arange(T), label] + 1e-12)), F

def grad_check(seed=7):
    """比较 STE 梯度与 F·P 的解析梯度 / 数值梯度。"""
    rng = np.random.default_rng(seed)
    T, n = 300, 6
    S = rng.normal(size=(T, n))
    P = softmax(S)
    F = top1_assign(S).mean(axis=0)
    Q = np.ones(n) / n
    # ∂P_i/∂S_tj = (1/T) p_ti (δ_ij - p_tj)
    J = [(1.0 / T) * P[:, [i]] * (np.eye(n)[i][None, :] - P) for i in range(n)]
    g_dot = sum(F[i] * J[i] for i in range(n)).ravel()
    g_ste = sum((F[i] - Q[i]) * J[i] for i in range(n)).ravel()
    cos = g_dot @ g_ste / (np.linalg.norm(g_dot) * np.linalg.norm(g_ste) + 1e-30)

    def Ldot(s):        # F 由 argtopk 给出，对 F·P 做中心差分
        S2 = s.reshape(T, n)
        return float((top1_assign(S2).mean(axis=0) * softmax(S2).mean(axis=0)).sum())
    eps, fd = 1e-6, np.zeros_like(S)
    for t in range(T):
        for j in range(n):
            sp, sm = S.copy(), S.copy()
            sp[t, j] += eps
            sm[t, j] -= eps
            fd[t, j] = (Ldot(sp) - Ldot(sm)) / (2 * eps)
    return cos, np.abs(g_ste.ravel() - fd.ravel()).max()

def main():
    alphas = [0.0, 4.0, 8.0, 16.0, 32.0]
    tv, ce, Fs = [], [], []
    for a in alphas:
        t, c, F = train(a)
        tv.append(t); ce.append(c); Fs.append(F)
    cos, fd_err = grad_check()
    x = np.arange(len(alphas))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.plot(x, tv, 'o-', color='tab:red')
    ax.set_xticks(x); ax.set_xticklabels([str(int(a)) for a in alphas])
    ax.set_xlabel(r'aux weight $\alpha$')
    ax.set_ylabel('load imbalance (TV)')
    ax.set_title('Aux Loss balances the load')
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(x, ce, 's-', color='tab:blue')
    ax.set_xticks(x); ax.set_xticklabels([str(int(a)) for a in alphas])
    ax.set_xlabel(r'aux weight $\alpha$')
    ax.set_ylabel('LM-style loss (CE)')
    ax.set_title('The price paid in language-model loss')
    ax.grid(alpha=0.3)

    ax = axes[2]
    w = 0.38
    ax.bar(np.arange(8) - w / 2, Fs[0], width=w, label=r'$\alpha=0$')
    ax.bar(np.arange(8) + w / 2, Fs[-1], width=w, label=r'$\alpha=32$')
    ax.axhline(1 / 8, color='k', ls='--', lw=1, label='uniform 1/n')
    ax.set_xlabel('expert index')
    ax.set_ylabel('load F_i')
    ax.set_title('Expert utilization')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_07_09_moe_aux_loss.png', dpi=150)

    print(f'alpha=0 : 不均衡度 TV={tv[0]:.4f}, CE={ce[0]:.4f}, '
          f'利用的专家数={int((Fs[0] > 1e-3).sum())}/8')
    print(f'alpha=32: 不均衡度 TV={tv[-1]:.4f}, CE={ce[-1]:.4f}, '
          f'利用的专家数={int((Fs[-1] > 1e-3).sum())}/8')
    print(f'STE 梯度与 F·P 解析梯度的余弦: {cos:.6f}')
    print(f'与 F·P 中心差分的最大误差: {fd_err:.2e}')
    print('已保存 fig_07_09_moe_aux_loss.png')


if __name__ == '__main__':
    main()
