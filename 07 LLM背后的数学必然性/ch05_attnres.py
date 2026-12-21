# -*- coding: utf-8 -*-
"""
Attention Residuals（AttnRes）：用层间 Attention 替代 Residuals
  - Residuals 等价于“所有历史状态等权求和”的下三角全 1 矩阵；
  - Full AttnRes：a_{t+1,s} ∝ exp(w_{t+1}·RMSNorm(y_s))；
  - Block AttnRes：分块求和压缩后再做 Block 间 Attention；
  - 验证少数几个 Block 即可逼近 Full 版。

运行：python ch05_attnres.py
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


def rmsnorm(x):
    return x / np.sqrt(np.mean(x ** 2) + 1e-8)


def softmax_rows(M, mask=None):
    M = M.copy()
    if mask is not None:
        M[~mask] = -np.inf
    M = M - M.max(axis=1, keepdims=True)
    E = np.exp(M)
    return E / E.sum(axis=1, keepdims=True)


def main():
    rng = np.random.default_rng(4)
    T, d = 8, 24          # T+1 个状态 y_0..y_T
    Y = rng.normal(size=(T + 1, d))
    Y += 0.25 * np.arange(T + 1)[:, None]  # 让状态随深度缓慢漂移
    Wq = rng.normal(size=(T + 1, d))

    # Residuals 的注意力矩阵（下三角全 1，等权求和）
    A_res = np.tril(np.ones((T + 1, T + 1)))

    # Full AttnRes：静态 query，Key 前加 RMSNorm
    Kn = np.vstack([rmsnorm(y) for y in Y])
    logits = Wq @ Kn.T
    mask = np.tril(np.ones((T + 1, T + 1), dtype=bool))
    A_full = softmax_rows(logits, mask)

    # Block AttnRes：Embedding 独立，其余每 m 层一个 Block
    def block_attention(m):
        blocks = [[0]] + [list(range(i, min(i + m, T + 1)))
                          for i in range(1, T + 1, m)]
        summaries = np.array([Y[idx].sum(axis=0) for idx in blocks])
        out = np.zeros((T + 1, d))
        for t in range(T + 1):
            b = next(k for k, idx in enumerate(blocks) if t in idx)
            logit = Wq[t] @ np.vstack([rmsnorm(s) for s in summaries[:b + 1]]).T
            alpha = np.exp(logit - logit.max())
            alpha /= alpha.sum()
            out[t] = (alpha[:, None] * summaries[:b + 1]).sum(axis=0)
        return out

    Y_full = A_full @ Y
    mse_vs_blocks = []
    max_blocks = 8
    for nb in range(1, max_blocks + 1):
        m = max(1, T // nb)
        Yb = block_attention(m)
        # 用余弦相似度衡量 Block 版与 Full 版输出的一致性
        cos = np.sum(Yb * Y_full) / (np.linalg.norm(Yb) * np.linalg.norm(Y_full) + 1e-12)
        mse_vs_blocks.append(cos)

    Y_block = block_attention(3)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))

    for ax, A, title in [(axes[0, 0], A_res, 'Residuals：等权求和'),
                         (axes[0, 1], A_full, 'Full AttnRes：层间 Softmax')]:
        im = ax.imshow(A, cmap='Blues', aspect='auto')
        ax.set_title(title)
        ax.set_xlabel('源层 s'); ax.set_ylabel('目标层 t')
        plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1, 0]
    ax.plot(Y.sum(axis=0), 'k--', lw=2, label='Residuals 等权和')
    ax.plot(Y_full.sum(axis=0), 'o-', ms=3, label='Full AttnRes 输出和')
    ax.plot(Y_block.sum(axis=0), 's-', ms=3, label='Block AttnRes 输出和')
    ax.set_title('不同层间连接的输出（各维求和）')
    ax.set_xlabel('隐藏维度'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(range(1, max_blocks + 1), mse_vs_blocks, 'o-')
    ax.set_xlabel('Block 数量')
    ax.set_ylabel('与 Full AttnRes 的余弦相似度')
    ax.set_title('少量 Block 即可逼近 Full 版')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_05_attnres.png', dpi=150)
    print('Block 数 vs 余弦相似度:', [f'{v:.4f}' for v in mse_vs_blocks])
    print('已保存 fig_07_05_attnres.png')


if __name__ == '__main__':
    main()
