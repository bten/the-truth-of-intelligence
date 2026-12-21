# -*- coding: utf-8 -*-
"""
我在 Performer 中发现了 Transformer-VQ 的踪迹
  - Transformer-VQ：K ≈ Delta C，注意力写成 exp(QC^T)(Delta^T V)；
  - Performer：随机特征 w_i 对应编码表 C，softmax(-||k-w_i||^2/2) 对应 Delta；
  - GMM/狄拉克视角：p(w|k_j) 取 one-hot 即 Transformer-VQ。

代码对比：精确 Attention、VQ 近似、Performer 随机特征近似的输出误差，
并展示软分配温度 tau -> 0 时退化为 VQ 的 one-hot 分配。

参考：苏剑林《我在Performer中发现了Transformer-VQ的踪迹》
      https://spaces.ac.cn/archives/9862

运行：python ch07_05_performer_vq.py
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

rng = np.random.default_rng(0)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def exact_attention(Q, K, V):
    A = softmax(Q @ K.T / np.sqrt(Q.shape[1]))
    return A @ V


def kmeans(K, m, iters=25):
    # 用等间隔样本初始化，保证不同 m 下的结果可比
    idx = np.linspace(0, len(K) - 1, m).astype(int)
    C = K[idx].copy()
    for _ in range(iters):
        D2 = ((K[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = D2.argmin(1)
        for y in range(m):
            if np.any(lab == y):
                C[y] = K[lab == y].mean(0)
    D2 = ((K[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return C, D2


def vq_attention(Q, K, V, C):
    D2 = ((K[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    Delta = np.zeros_like(D2)
    Delta[np.arange(len(K)), D2.argmin(1)] = 1.0
    S = np.exp(Q @ C.T / np.sqrt(Q.shape[1]))   # n x m
    num = S @ (Delta.T @ V)
    den = S @ Delta.sum(0)
    return num / den[:, None]


def soft_vq_attention(Q, K, V, C, tau):
    D2 = ((K[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    P = softmax(-D2 / (2 * tau ** 2))
    S = np.exp(Q @ C.T / np.sqrt(Q.shape[1]))
    return (S @ (P.T @ V)) / (S @ P.sum(0))[:, None]


def performer_attention(Q, K, V, m):
    d = Q.shape[1]
    W = rng.normal(size=(d, m))                        # omega ~ N(0, I)
    qs, ks = Q / np.sqrt(d), K / np.sqrt(d)             # 把 scale 吸收进 q,k
    qf = np.exp(qs @ W)                                # n x m
    kf = np.exp(-0.5 * ((ks[:, None, :] - W.T[None, :, :]) ** 2).sum(-1))
    return (qf @ (kf.T @ V)) / (qf @ kf.sum(0))[:, None]


def rel_err(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def main():
    n, d, dv = 128, 8, 8
    Q, K, V = rng.normal(size=(n, d)), rng.normal(size=(n, d)), rng.normal(size=(n, dv))
    ref = exact_attention(Q, K, V)

    ms = [4, 8, 16, 32, 64, 128]
    err_vq, err_pf = [], []
    for m in ms:
        C, _ = kmeans(K, m)
        err_vq.append(rel_err(vq_attention(Q, K, V, C), ref))
        err_pf.append(rel_err(performer_attention(Q, K, V, m), ref))

    # 软分配温度扫描（取 m=16 的编码表）
    C, _ = kmeans(K, 16)
    taus = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    base = vq_attention(Q, K, V, C)
    err_soft, ents, sims = [], [], []
    D2 = ((K[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    kf = np.exp(-0.5 * D2)                                  # Performer 的 k 特征（中心取 C）
    kf_row = kf / kf.sum(1, keepdims=True)
    for t in taus:
        out = soft_vq_attention(Q, K, V, C, t)
        P = softmax(-D2 / (2 * t ** 2))
        err_soft.append(rel_err(out, base))
        ents.append(-np.mean((P * np.log(P + 1e-12)).sum(1)) / np.log(C.shape[0]))
        sims.append(float(kf_row.ravel() @ P.ravel() /
                          (np.linalg.norm(kf_row) * np.linalg.norm(P))))

    hard_err = rel_err(base, ref)
    print('m\tVQ误差\tPerformer误差')
    for m, e1, e2 in zip(ms, err_vq, err_pf):
        print(f'{m}\t{e1:.4f}\t{e2:.4f}')
    print(f'精确 Attention 输出范数: {np.linalg.norm(ref):.4f}')
    print(f'VQ(m=16) 相对误差: {err_vq[2]:.4f}；Performer(m=16): {err_pf[2]:.4f}')
    print(f'软分配 tau=0.05 -> 相对 VQ 误差 {err_soft[0]:.2e}，归一化熵 {ents[0]:.3f}')
    print(f'软分配 tau=1.0  -> 相对 VQ 误差 {err_soft[4]:.2f}，归一化熵 {ents[4]:.3f}')
    print(f'Performer 特征与软分配在 tau=1 的余弦相似度: {sims[4]:.4f}')
    print(f'hard VQ 相对精确 Attention 误差: {hard_err:.4f}')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.loglog(ms, err_vq, 'o-', label='Transformer-VQ')
    ax.loglog(ms, err_pf, 's--', label='Performer 随机特征')
    ax.set_xlabel('编码表/特征数 m')
    ax.set_ylabel('相对误差')
    ax.set_title('VQ 在 m=n 时精确；Performer 收敛较慢')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.semilogx(taus, err_soft, 'o-', label='软 VQ 与 hard VQ 的差异')
    ax2 = ax.twinx()
    ax2.semilogx(taus, ents, 'r^--', label='归一化分配熵')
    ax.set_xlabel(r'温度 $\tau$')
    ax.set_ylabel('相对误差（对 hard VQ）')
    ax2.set_ylabel('归一化熵', color='r')
    ax.set_title(r'$\tau\to0$：软分配退化为 one-hot $\Delta$')
    ax.grid(alpha=0.3)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=8, loc='center left')

    ax = axes[2]
    ax.semilogx(taus, sims, 'o-')
    ax.axhline(1.0, color='gray', ls=':')
    ax.set_xlabel(r'温度 $\tau$')
    ax.set_ylabel('与 Performer 特征的余弦相似度')
    ax.set_title(r'Performer 特征 = 高斯软分配（$\tau=1$）')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_05_performer_vq.png', dpi=150)
    print('已保存 fig_07_05_performer_vq.png')


if __name__ == '__main__':
    main()
