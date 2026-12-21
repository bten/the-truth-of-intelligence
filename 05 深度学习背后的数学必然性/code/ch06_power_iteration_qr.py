# -*- coding: utf-8 -*-
"""
基于流式幂迭代的 Muon 实现（4）：原理
  - 证明 QR 型幂迭代收敛到右奇异矩阵，速度为相邻奇异值之比；
  - 验证“右乘上三角阵不改变 QR”的预处理器视角；
  - 模拟 SCQR 的误差不累积（最后一步精确 QR 即修正）。

运行：python ch06_power_iteration_qr.py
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


def random_with_spectrum(s, n=100, seed=0):
    rng = np.random.default_rng(seed)
    m = len(s)
    U, _ = np.linalg.qr(rng.normal(size=(n, m)))
    V, _ = np.linalg.qr(rng.normal(size=(m, m)))
    return U @ np.diag(s) @ V.T


def subspace_error(V1, V2):
    return np.linalg.norm(V1 @ V1.T - V2 @ V2.T)


def scqr(A, eps=1e-9):
    m = A.shape[1]
    M = A.T @ A
    lam = eps * np.linalg.norm(M, 'fro')
    R = np.linalg.cholesky(M + lam * np.eye(m)).T
    return np.linalg.solve(R.T, A.T).T


def main():
    n, m = 120, 60
    # 两组谱：慢收敛（相邻比值接近 1）与快收敛
    s_slow = np.linspace(1.0, 0.85, m)
    s_fast = np.exp(-0.25 * np.arange(m))
    A_slow = random_with_spectrum(s_slow, n, 1)
    A_fast = random_with_spectrum(s_fast, n, 2)

    def power_curve(A, T=60):
        V = np.eye(A.shape[1])
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        V_true = Vt.T
        errs = []
        for _ in range(T):
            V, _ = np.linalg.qr(A.T @ (A @ V))
            errs.append(subspace_error(V, V_true))
        return np.array(errs)

    err_slow = power_curve(A_slow)
    err_fast = power_curve(A_fast)

    # 预处理器：QR(A) = QR(A R)，R 为上三角阵
    R = np.triu(np.random.default_rng(5).normal(size=(m, m)))
    R += np.diag(np.abs(np.diag(R)) + 0.5)
    Q1, _ = np.linalg.qr(A_fast)
    Q2, _ = np.linalg.qr(A_fast @ R)
    # 统一符号后比较
    signs = np.sign(np.sum(Q1 * Q2, axis=0))
    Q2s = Q2 * signs
    prep_err = np.linalg.norm(Q1 - Q2s) / np.sqrt(m)

    # SCQR 误差不累积：连续多次 SCQR 后再做一次精确 QR
    V = np.eye(m)
    V_true = np.linalg.svd(A_slow, full_matrices=False)[2].T
    err_scqr = []
    for _ in range(30):
        V = scqr(A_slow.T @ (A_slow @ V))
        err_scqr.append(subspace_error(V, V_true))
    V_exact, _ = np.linalg.qr(A_slow.T @ (A_slow @ V))
    err_after_exact = subspace_error(V_exact, V_true)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.semilogy(err_slow, label='谱缓慢衰减(比值≈0.85)')
    ax.semilogy(err_fast, label='谱快速衰减(指数)')
    ax.set_xlabel('幂迭代步数')
    ax.set_ylabel('子空间误差')
    ax.set_title('收敛速度由相邻奇异值之比决定')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1]
    labels = ['QR(A)', 'QR(AR)', '连续SCQR', 'SCQR+精确QR']
    vals = [0.0, prep_err, err_scqr[-1], err_after_exact]
    ax.bar(labels, vals, color=['gray', 'C0', 'C1', 'C2'])
    ax.set_yscale('log')
    ax.set_ylabel('相对误差')
    ax.set_title('右乘上三角阵不改变 QR；SCQR 误差可修正')
    for i, v in enumerate(vals):
        ax.text(i, max(v, 1e-16), f'{v:.1e}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_05_06_power_qr.png', dpi=150)
    print('预处理器相对误差:', prep_err)
    print('连续SCQR误差:', err_scqr[-1])
    print('再做一次精确QR后误差:', err_after_exact)
    print('已保存 fig_05_06_power_qr.png')


if __name__ == '__main__':
    main()
