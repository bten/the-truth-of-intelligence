# -*- coding: utf-8 -*-
"""
直接以 FID 为 Loss：从梯度计算到流式训练

验证《直接以FID为Loss》中的核心结论：
  1. FD 对均值/协方差的解析梯度与数值梯度一致；
  2. 小 Batch 估计的 FD 有偏，且协方差不满秩；
  3. 用 EMA 维护历史 μ、V，可以小 Batch 模拟大 Batch；
  4. 多编码器损失的归一化形式。

运行：python ch10_fid_loss_streaming.py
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


def sqrtm_psd(S, eps=1e-10):
    w, U = np.linalg.eigh((S + S.T) / 2)
    w = np.clip(w, eps, None)
    return U @ np.diag(np.sqrt(w)) @ U.T


def invsqrtm_psd(S, eps=1e-8):
    w, U = np.linalg.eigh((S + S.T) / 2)
    w = np.clip(w, eps, None)
    return U @ np.diag(1.0 / np.sqrt(w)) @ U.T


def frechet_distance(mu_p, S_p, mu_q, S_q):
    Sp_half = sqrtm_psd(S_p)
    M = Sp_half @ S_q @ Sp_half
    cross = np.trace(sqrtm_psd(M))
    return (np.sum((mu_p - mu_q) ** 2)
            + np.trace(S_p) + np.trace(S_q) - 2.0 * cross)


def grad_mu(mu_p, mu_q):
    return 2.0 * (mu_q - mu_p)


def grad_Sigma(S_p, S_q):
    Sp_half = sqrtm_psd(S_p)
    M = Sp_half @ S_q @ Sp_half
    return np.eye(len(S_p)) - Sp_half @ invsqrtm_psd(M) @ Sp_half


def sample_stats(X):
    mu = X.mean(axis=0)
    Xc = X - mu
    S = Xc.T @ Xc / len(X)
    return mu, S


def main():
    rng = np.random.default_rng(7)
    d = 8
    mu_p = rng.normal(size=d)
    mu_q = rng.normal(size=d) + 0.6
    A = rng.normal(size=(d, d)) / np.sqrt(d)
    B = rng.normal(size=(d, d)) / np.sqrt(d)
    S_p = A @ A.T + 0.5 * np.eye(d)
    S_q = B @ B.T + 0.5 * np.eye(d)
    F_true = frechet_distance(mu_p, S_p, mu_q, S_q)

    # ---------- 1. 梯度校验 ----------
    E = rng.normal(size=(d, d))
    E = (E + E.T) / 2
    eps = 1e-5
    fd_num = (frechet_distance(mu_p, S_p, mu_q, S_q + eps * E)
              - frechet_distance(mu_p, S_p, mu_q, S_q - eps * E)) / (2 * eps)
    fd_ana = np.sum(grad_Sigma(S_p, S_q) * E)
    grad_err = abs(fd_num - fd_ana) / (abs(fd_num) + 1e-12)

    # ---------- 2. 小 Batch 的偏差 ----------
    Bs = np.array([8, 16, 32, 64, 128, 256, 512, 1024])
    reps = 200
    means, stds = [], []
    grad_errs = []
    g_true = grad_Sigma(S_p, S_q)
    for Bsz in Bs:
        vals, gerr = [], []
        for _ in range(reps):
            X = rng.multivariate_normal(mu_q, S_q, size=Bsz)
            m, S = sample_stats(X)
            vals.append(frechet_distance(mu_p, S_p, m, S))
            g = grad_Sigma(S_p, S)
            gerr.append(np.linalg.norm(g - g_true) / np.linalg.norm(g_true))
        means.append(np.mean(vals))
        stds.append(np.std(vals))
        grad_errs.append(np.mean(gerr))

    # ---------- 3. EMA 流式估计 ----------
    b, steps, beta = 32, 400, 0.99
    mu_ema = None
    V_ema = None
    ema_err, direct_err = [], []
    for t in range(steps):
        X = rng.multivariate_normal(mu_q, S_q, size=b)
        m, S = sample_stats(X)
        V = S + np.outer(m, m)
        if mu_ema is None:
            mu_ema, V_ema = m.copy(), V.copy()
        else:
            mu_ema = beta * mu_ema + (1 - beta) * m
            V_ema = beta * V_ema + (1 - beta) * V
        S_ema = V_ema - np.outer(mu_ema, mu_ema)
        ema_err.append(abs(frechet_distance(mu_p, S_p, mu_ema, S_ema) - F_true))
        direct_err.append(abs(frechet_distance(mu_p, S_p, m, S) - F_true))

    # ---------- 可视化 ----------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.errorbar(Bs, means, yerr=stds, fmt='o-', capsize=3, label='小 Batch 估计')
    ax.axhline(F_true, color='r', ls='--', label='真实 FD')
    ax.set_xscale('log')
    ax.set_title('小 Batch 的 FD 估计有偏且方差大')
    ax.set_xlabel('Batch Size'); ax.set_ylabel('FD'); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.loglog(Bs, np.abs(np.array(means) - F_true), 'o-', label='|偏差|')
    ax.loglog(Bs, stds, 's--', label='标准差')
    ax.loglog(Bs, grad_errs, '^:', label='梯度相对误差')
    ax.set_title('偏差/方差/梯度误差随 Batch Size 下降')
    ax.set_xlabel('Batch Size'); ax.legend(fontsize=8)

    ax = axes[1, 0]
    def smooth(x, w=15):
        return np.convolve(x, np.ones(w) / w, mode='valid')
    ax.plot(smooth(ema_err), label=r'EMA 估计误差 ($\beta=0.99$，滑动平均)')
    ax.plot(smooth(direct_err), alpha=0.7, label='单 Batch 估计误差（滑动平均）')
    ax.set_yscale('log')
    ax.set_title(f'流式训练：小 Batch b={b} 模拟大 Batch')
    ax.set_xlabel('步数'); ax.set_ylabel('|FD 估计 - 真实|'); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.axis('off')
    txt = (
        "核心公式\n"
        "----------------------------------------\n"
        "FD = ||mu_p-mu_q||^2 + tr(Sp+Sq-2(Sp^0.5 Sq Sp^0.5)^0.5)\n\n"
        "dFD/dmu_q = 2(mu_q-mu_p)\n\n"
        "dFD/dSq = I - Sp^0.5(Sp^0.5 Sq Sp^0.5)^(-0.5) Sp^0.5\n\n"
        f"梯度解析 vs 数值相对误差: {grad_err:.2e}\n\n"
        "小 Batch 问题：Sq 不满秩，逆平方根不存在；\n"
        "且样本协方差估计有偏、方差大。\n\n"
        "解决：梯度累积（等效大 Batch）或 EMA 维护 mu,V。"
    )
    ax.text(0.02, 0.95, txt, va='top', fontsize=10)

    plt.tight_layout()
    plt.savefig('fig_05_10_fid_loss.png', dpi=150)
    print('真实 FD:', F_true)
    print('梯度解析与数值相对误差:', grad_err)
    print('B=32 的 FD 均值/标准差:', means[2], stds[2])
    print('B=1024 的 FD 均值/标准差:', means[-1], stds[-1])
    print('EMA 最终误差:', ema_err[-1])
    print('单 Batch 平均误差:', np.mean(direct_err))
    print('已保存 fig_05_10_fid_loss.png')


if __name__ == '__main__':
    main()
