# -*- coding: utf-8 -*-
"""
基于流式幂迭代的 Muon 实现（2）：加速
  - 单次 QR 与双重 QR 的待 Cholesky 矩阵条件数对比；
  - SCQR2：先用大 lambda 修正条件数，再用小 lambda 修正正交性。

运行：python ch06_streaming_pi_accel.py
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


def make_matrix(cond, n=90, m=50, seed=0):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(n, m)))
    V, _ = np.linalg.qr(rng.normal(size=(m, m)))
    s = np.logspace(0, -np.log10(cond), m)  # s_max=1, s_min=1/cond
    return U @ np.diag(s) @ V.T


def scqr(A, eps):
    m = A.shape[1]
    M = A.T @ A
    lam = eps * np.linalg.norm(M, 'fro')
    R = np.linalg.cholesky(M + lam * np.eye(m)).T
    return np.linalg.solve(R.T, A.T).T


def orth_err(Q):
    return np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), 'fro')


def main():
    conds = np.logspace(0.5, 4, 10)
    c_single, c_double = [], []
    for c in conds:
        M = make_matrix(c)
        V = np.eye(M.shape[1])
        C1 = V.T @ (M.T @ M) @ (M.T @ M) @ V   # 单次 QR 的输入 Gram
        Q1 = scqr(M @ V, 1e-9)
        C2 = Q1.T @ (M @ M.T) @ Q1              # 双重 QR 的输入 Gram
        c_single.append(np.linalg.cond(C1))
        c_double.append(np.linalg.cond(C2))

    # SCQR2：固定病态矩阵，比较一次与两次修正
    M = make_matrix(1e4, seed=2)
    Q_bad = scqr(M, 1e-9)               # 小正则，可能不准
    Q1 = scqr(M, 1e-4)                  # 大正则，先降条件数
    Q2 = scqr(Q1, 1e-8)                 # 小正则，修正正交性
    errs = [orth_err(Q_bad), orth_err(Q1), orth_err(Q2)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.loglog(conds, c_single, 'o-', label=r'单次 QR: $\kappa\approx\kappa(M)^4$')
    ax.loglog(conds, c_double, 's--', label=r'双重 QR: $\kappa\approx\kappa(M)^2$')
    ax.loglog(conds, conds ** 4, ':', color='gray')
    ax.loglog(conds, conds ** 2, ':', color='gray')
    ax.set_xlabel(r'$\kappa(M)$')
    ax.set_ylabel('待 Cholesky 矩阵条件数')
    ax.set_title('多一次 QR 反而把条件数从四次方降到平方')
    ax.legend(fontsize=9); ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.bar(['SCQR(小λ)', 'SCQR(大λ)', 'SCQR2(大λ→小λ)'], errs,
           color=['C1', 'C3', 'C0'])
    ax.set_yscale('log')
    ax.set_ylabel(r'$\|Q^TQ-I\|_F$')
    ax.set_title('SCQR2 先降条件数、再修正正交性')
    for i, v in enumerate(errs):
        ax.text(i, max(v, 1e-16), f'{v:.1e}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_05_06_streaming_accel.png', dpi=150)
    print('单次/双重 QR 条件数(最后一个点):', c_single[-1], c_double[-1])
    print('正交误差:', errs)
    print('已保存 fig_05_06_streaming_accel.png')


if __name__ == '__main__':
    main()
