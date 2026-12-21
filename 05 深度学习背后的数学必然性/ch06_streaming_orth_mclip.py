# -*- coding: utf-8 -*-
"""
基于流式幂迭代的 Muon 实现（5）：延伸
  - 每一步只做一次 Newton-Schulz 迭代，把参数流式投影回正交流形；
  - 逐一裁剪主奇异值（SVD1），流式实现 mclip。

运行：python ch06_streaming_orth_mclip.py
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


def ns_step(X):
    """三次 Newton-Schulz 单步：X <- 1.5X - 0.5 X X^T X。"""
    return 1.5 * X - 0.5 * X @ (X.T @ X)


def orth_error(X):
    m = min(X.shape)
    Y = X[:m, :m] if X.shape[0] >= X.shape[1] else X[:, :m].T
    return np.linalg.norm(Y.T @ Y - np.eye(Y.shape[1]))


def sigma_max_vecs(W):
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    return s[0], U[:, 0:1], Vt[0:1, :].T


def main():
    rng = np.random.default_rng(7)

    # ---------- 1. 流式正交投影：每步一次 NS ----------
    n, m = 80, 50
    Q0, _ = np.linalg.qr(rng.normal(size=(n, m)))
    W0 = Q0 + 0.15 * rng.normal(size=(n, m)) / np.sqrt(n)

    full_err, stream_err = [], []
    Xf = W0.copy()
    Xs = W0.copy()
    for _ in range(8):
        Xf = ns_step(Xf)
        full_err.append(orth_error(Xf))
        Xs = ns_step(Xs)  # 每步同样只执行一次，作为“流式”对照
        stream_err.append(orth_error(Xs))

    # 若每步参数只轻微漂移，流式一步即可维持正交
    drift_err = []
    Xd = Q0.copy()
    for _ in range(30):
        Xd = Xd + 0.01 * rng.normal(size=(n, m)) / np.sqrt(n)  # 参数更新造成的漂移
        Xd = ns_step(Xd)  # 每步只修正一次
        drift_err.append(orth_error(Xd))

    # ---------- 2. 逐一裁剪主奇异值实现 mclip ----------
    s_target = np.array([3.0, 2.4, 1.8, 0.9, 0.6, 0.4, 0.2])
    mm = len(s_target)
    U, _ = np.linalg.qr(rng.normal(size=(20, mm)))
    V, _ = np.linalg.qr(rng.normal(size=(mm, mm)))
    W = (U * s_target) @ V.T

    tau = 1.0
    exact = np.minimum(s_target, tau)
    s_hist = [np.linalg.svd(W, compute_uv=False).copy()]
    Wi = W.copy()
    for _ in range(6):
        s1, u1, v1 = sigma_max_vecs(Wi)
        Wi = Wi - max(s1 - tau, 0.0) * u1 @ v1.T
        s_hist.append(np.linalg.svd(Wi, compute_uv=False).copy())
    s_hist = np.array(s_hist)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.semilogy(drift_err, 'o-', ms=3, label='每步一次 NS（流式）')
    ax.set_xlabel('训练步（每步仅修正一次）')
    ax.set_ylabel(r'$\|X^TX-I\|_F$')
    ax.set_title('参数缓变时，单步 NS 足以维持正交')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1]
    for k in range(mm):
        ax.plot(s_hist[:, k], 'o-', ms=3, label=f'第{k + 1}大奇异值')
    ax.plot(np.full(7, tau), color='k', ls=':', lw=1, label=r'阈值 $\tau=1$')
    ax.set_xlabel('裁剪轮数')
    ax.set_ylabel('奇异值')
    ax.set_title('逐一裁剪主奇异值 = 流式 mclip')
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_streaming_orth.png', dpi=150)
    print('最终奇异值:', s_hist[-1])
    print('精确 mclip :', exact)
    print('已保存 fig_05_06_streaming_orth.png')


if __name__ == '__main__':
    main()
