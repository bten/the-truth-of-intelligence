# -*- coding: utf-8 -*-
"""
为什么我们偏爱各向同性？基于最速下降的理解
  - 参数更新 W <- W - eta X^T dL/dY 使输出变化
        Delta Y = -eta X X^T dL/dY。
    只有当 X X^T 接近单位阵的倍数时，Delta Y 才与 -dL/dY 同向，
    即参数层的最速下降才同时是特征层的最速下降。
  - Muon：W <- W - eta msign(X^T G)，输出变化为
        Delta Y = -eta X msign(X^T G)，
    当 X X^T = I 时严格有 Delta Y = -eta msign(G)。
  - 实验：取 b<=d 的正交行特征（此时 X X^T=I），再按协方差 diag(eig) 各向异性缩放；
          条件数 kappa 增大时原始特征余弦下降，白化/对角标准化后恢复为 1。

参考：苏剑林《为什么我们偏爱各向同性？基于最速下降的理解》
      https://spaces.ac.cn/archives/11549

运行：python ch06_isotropy_steepest_descent.py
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

RNG = np.random.default_rng(0)
B, DIN, DOUT = 32, 64, 8


def msign(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def cosine(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def orthonormal_rows():
    """b<=d 时，取正交矩阵的前 b 行，使 X X^T = I 严格成立。"""
    Q, _ = np.linalg.qr(RNG.normal(size=(DIN, DIN)))
    return Q[:B]


def make_X(kappa):
    eig = np.logspace(0, -np.log10(kappa), DIN)
    return orthonormal_rows() * np.sqrt(eig), eig


def main():
    kappas = [1, 3, 10, 30, 100, 300, 1000]
    cos_sgd, cos_white, cos_diag = [], [], []
    cos_muon, cos_muon_white = [], []

    for kappa in kappas:
        X, eig = make_X(kappa)
        G = RNG.normal(size=(B, DOUT))
        M = msign(G)

        cos_sgd.append(cosine(X @ (X.T @ G), G))

        Xw = X / np.sqrt(eig)                  # 精确白化
        cos_white.append(cosine(Xw @ (Xw.T @ G), G))

        Xs = X / X.std(axis=0)                 # 对角标准化（BN/LN 的近似）
        cos_diag.append(cosine(Xs @ (Xs.T @ G), G))

        cos_muon.append(cosine(X @ msign(X.T @ G), M))
        cos_muon_white.append(cosine(Xw @ msign(Xw.T @ G), M))

    print('kappa\tSGD\t白化\t对角标准化\tMuon\tMuon+白化')
    for i, k in enumerate(kappas):
        print(f'{k}\t{cos_sgd[i]:.4f}\t{cos_white[i]:.4f}\t{cos_diag[i]:.4f}\t'
              f'{cos_muon[i]:.4f}\t{cos_muon_white[i]:.4f}')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.semilogx(kappas, cos_sgd, 'o-', label='原始特征 (SGD)')
    ax.semilogx(kappas, cos_white, 's--', label='白化后 (SGD)')
    ax.semilogx(kappas, cos_diag, '^-.', label='对角标准化')
    ax.set_xlabel(r'协方差条件数 $\kappa$')
    ax.set_ylabel('与特征最速方向的余弦')
    ax.set_title('各向同性让参数层与特征层最速下降重合')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.semilogx(kappas, cos_muon, 'o-', label='原始特征 (Muon)')
    ax.semilogx(kappas, cos_muon_white, 's--', label='白化后 (Muon)')
    ax.set_xlabel(r'协方差条件数 $\kappa$')
    ax.set_ylabel(r'$\cos(\Delta Y,\ \mathrm{msign}(G))$')
    ax.set_title('Muon 同样依赖各向同性')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_isotropy.png', dpi=150)

    X, _ = make_X(1)
    G = RNG.normal(size=(B, DOUT))
    print(f'各向同性时 ||XX^T-I||_max：{np.abs(X @ X.T - np.eye(B)).max():.2e}')
    print(f'各向同性时 SGD 余弦：{cosine(X @ (X.T @ G), G):.4f}')
    print(f'各向同性时 Muon 余弦：{cosine(X @ msign(X.T @ G), msign(G)):.4f}')
    print('已保存 fig_05_06_isotropy.png')


if __name__ == '__main__':
    main()
