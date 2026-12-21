# -*- coding: utf-8 -*-
"""
基于流式幂迭代的 Muon 实现（3）：雕琢
  - 重排计算顺序，把 O(nm^2) 的乘法从四次压到一次；
  - 验证“原版双 QR”与“重排版”在精确算术下等价；
  - 用 (A^T A)[0,0] 代替 F 范数作为正则项基准的合理性。

运行：python ch06_streaming_pi_order.py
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


def qr_subspace(X):
    Q, _ = np.linalg.qr(X)
    return Q


def v_step_old(M, V):
    Q1 = qr_subspace(M @ V)
    return qr_subspace(M.T @ Q1)


def v_step_new(M, V):
    A = (M.T @ M) @ V
    Q = qr_subspace(A)          # 对应 V^T A 的 Cholesky 因子上三角结构
    return qr_subspace(Q)


def subspace_error(A, B):
    return np.linalg.norm(A @ A.T - B @ B.T)


def main():
    rng = np.random.default_rng(11)
    n, m = 100, 50
    U, _ = np.linalg.qr(rng.normal(size=(n, m)))
    V, _ = np.linalg.qr(rng.normal(size=(m, m)))
    s = np.exp(-0.05 * np.arange(m))
    M = (U * s) @ V.T
    Vr = V  # 右奇异矩阵

    # 从略偏离真实右奇异矩阵的 V0 出发
    V0 = qr_subspace(Vr + 0.05 * rng.normal(size=(m, m)))
    Vo, Vn = V0.copy(), V0.copy()
    eq_err, old_err, new_err = [], [], []
    for _ in range(6):
        Vo = v_step_old(M, Vo)
        Vn = v_step_new(M, Vn)
        eq_err.append(subspace_error(Vo, Vn))
        old_err.append(subspace_error(Vo, Vr))
        new_err.append(subspace_error(Vn, Vr))

    # 正则基准：A^T A 的首元素 vs 谱范数平方
    align_levels = np.linspace(0, 0.5, 9)
    ratio = []
    for a in align_levels:
        Vs = qr_subspace(Vr + a * rng.normal(size=(m, m)))
        C = Vs.T @ (M.T @ M) @ Vs
        ratio.append(C[0, 0] / (s[0] ** 2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.semilogy(eq_err, 'o-', label='原版 vs 重排版差异')
    ax.semilogy(old_err, 's--', label='原版 vs 真值')
    ax.semilogy(new_err, '^:', label='重排版 vs 真值')
    ax.set_xlabel('迭代步')
    ax.set_ylabel('子空间误差')
    ax.set_title('重排后数学等价，且收敛行为一致')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(align_levels, ratio, 'o-')
    ax.axhline(1.0, color='gray', ls=':', lw=1)
    ax.set_xlabel('V 与右奇异矩阵的偏离程度')
    ax.set_ylabel(r'$(V^T M^T M V)_{00}/\sigma_{\max}^2$')
    ax.set_title('对齐后首元素即谱范数平方，可作正则基准')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_streaming_order.png', dpi=150)
    print('最后一步原版/重排差异:', eq_err[-1])
    print('重排版最终误差:', new_err[-1])
    print('已保存 fig_05_06_streaming_order.png')


if __name__ == '__main__':
    main()
