# -*- coding: utf-8 -*-
"""
DeltaNet 的核心逆矩阵的元素总是在 [-1, 1] 内
  - X = I + K K^T ⊙ M^-，其中 ||k_i|| <= 1、M 为下三角全 1 掩码；
  - 结论：Y = X^{-1} 的每个元素都落在 [-1, 1]；
  - 显式形式（t>i）：
        Y_{t,i} = -k_i^T H_{i+1 -> t-1} k_t,
        H_{r->t} = (I-k_r k_r^T)...(I-k_t k_t^T)
  - 证明要点：||(I-k k^T)x||^2 = ||x||^2 + (k^Tx)^2(||k||^2-2) <= ||x||^2。
  - 实验：归一化 K 时 max|Y| <= 1；放大 K 的模长后该性质失效。

参考：苏剑林《DeltaNet的核心逆矩阵的元素总是在[-1, 1]内》
      https://spaces.ac.cn/archives/11563

运行：python ch05_deltanet_inverse_bounds.py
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

N, D = 12, 8
RNG = np.random.default_rng(0)


def build(K):
    G = K @ K.T
    M = np.tril(np.ones((N, N)), -1)
    X = np.eye(N) + G * M
    return X, np.linalg.inv(X)


def explicit_Y(K):
    """按 Y_{t,i} = -k_i^T H_{i+1->t-1} k_t 逐元素计算。"""
    Y = np.zeros((N, N))
    for t in range(N):
        for i in range(t):
            H = np.eye(D)
            for r in range(i + 1, t):
                H = H @ (np.eye(D) - np.outer(K[r], K[r]))
            Y[t, i] = -K[i] @ H @ K[t]
        Y[t, t] = 1.0
    return Y


def main():
    K = RNG.normal(size=(N, D))
    K /= np.linalg.norm(K, axis=1, keepdims=True)

    X, Y = build(K)
    Ye = explicit_Y(K)
    print(f'归一化 K：max|X|={np.abs(X).max():.4f}, max|Y|={np.abs(Y).max():.4f}')
    print(f'显式公式与矩阵求逆最大误差：{np.abs(Y - Ye).max():.2e}')

    scales = [0.5, 1.0, 1.2, 1.5, 2.0, 3.0]
    maxY = []
    for s in scales:
        Ks = K * s
        _, Ys = build(Ks)
        maxY.append(np.abs(Ys).max())
    print('缩放\tmax|Y|')
    for s, m in zip(scales, maxY):
        print(f'{s}\t{m:.4f}')

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))

    im = axes[0].imshow(X, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0].set_title(r'$X=I+KK^\top\odot M^-$')
    plt.colorbar(im, ax=axes[0], fraction=0.046)

    im = axes[1].imshow(Y, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[1].set_title(r'$Y=X^{-1}$：全部元素落在 [-1,1]')
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    axes[2].plot(scales, maxY, 'o-')
    axes[2].axhline(1.0, color='r', ls='--', label='上界 1')
    axes[2].set_xlabel(r'$\|k_i\|$ 的缩放倍数')
    axes[2].set_ylabel(r'$\max|Y_{ij}|$')
    axes[2].set_title('模长 <= 1 是结论成立的关键')
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_05_deltanet_inverse.png', dpi=150)
    print('已保存 fig_07_05_deltanet_inverse.png')


if __name__ == '__main__':
    main()
