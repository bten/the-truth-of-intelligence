"""
Johnson-Lindenstrauss 引理（应用篇）：随机投影、局部敏感哈希与随机 SVD
参考：苏剑林《让人惊叹的Johnson-Lindenstrauss引理：应用篇》
      https://spaces.ac.cn/archives/8706

要点：
1. 随机投影：A ~ N(0, 1/n)^{n x m}，用 A v 把 m 维向量降到 n 维，
   并以高概率保持两两距离（JL 引理）。
2. 局部敏感哈希：cos(v_i, v_j) ≈ cos(sign(A v_i), sign(A v_j))，
   随机投影 + 符号二值化即可近似保持余弦相似度。
3. 随机 SVD：取 n x k 的高斯矩阵 Q 并正交化，M ≈ M Q Q^T，
   只需对小矩阵 M Q 做 SVD，便得到 M 的近似分解。
4. 词向量维度、注意力 head_size 的选择也由 JL 的 O(log N) 给出。

本脚本测量随机投影的距离失真随目标维度的变化、符号哈希的余弦误差，
以及随机 SVD 的近似误差随 k 的衰减。
"""

import numpy as np
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def pairwise_dist(X):
    D = cdist(X, X)
    iu = np.triu_indices(X.shape[0], 1)
    return D[iu]


def main():
    rng = np.random.default_rng(8706)

    # ---------- (A) 随机投影的距离失真 ----------
    N, m = 400, 800
    X = rng.standard_normal((N, m))
    d_true = pairwise_dist(X)
    n_list = np.array([4, 8, 16, 32, 64, 128, 256, 512])
    mean_err, max_err = [], []
    for n in n_list:
        A = rng.standard_normal((n, m)) / np.sqrt(n)
        Y = X @ A.T
        d_proj = pairwise_dist(Y)
        rel = np.abs(d_proj / d_true - 1.0)
        mean_err.append(rel.mean())
        max_err.append(rel.max())
    eps_pred = np.sqrt(24.0 * np.log(N) / n_list)
    idx64 = int(np.where(n_list == 64)[0][0])
    print(f'[1] 随机投影 m={m}->n=64：平均相对失真={mean_err[idx64]:.4f}，'
          f'最大={max_err[idx64]:.4f}；JL 充分界 eps=sqrt(24lnN/n)={eps_pred[idx64]:.3f}'
          f'（>1，界在此已失效）')
    print(f'    要满足 eps=0.2，JL 界要求 n≈{24 * np.log(N) / 0.04:.0f} 维；'
          f'实测 n=256 时最大失真={max_err[-2]:.4f}')

    # ---------- (B) 符号哈希保持余弦 ----------
    Nl, ml, n_hash = 300, 100, 256
    Xl = rng.standard_normal((Nl, ml))
    A = rng.standard_normal((n_hash, ml)) / np.sqrt(n_hash)
    B = np.sign(Xl @ A.T)
    norms = np.linalg.norm(Xl, axis=1)
    true_cos = np.clip(Xl @ Xl.T / (norms[:, None] * norms[None]), -1, 1)
    bin_cos = B @ B.T / n_hash
    iu = np.triu_indices(Nl, 1)
    lsh_mae = np.abs(bin_cos[iu] - true_cos[iu]).mean()
    print(f'[2] 符号哈希（m={ml}, 哈希位数={n_hash}）：与真实余弦的'
          f'平均绝对误差={lsh_mae:.4f}，相关系数='
          f'{np.corrcoef(bin_cos[iu], true_cos[iu])[0, 1]:.4f}')

    # ---------- (C) 随机 SVD（range finder 形式）----------
    mm, nn, rank = 600, 500, 30
    U = rng.standard_normal((mm, rank))
    V = rng.standard_normal((nn, rank))
    M = U @ V.T + 1e-3 * rng.standard_normal((mm, nn))
    fro = np.linalg.norm(M, 'fro')
    ks = [5, 10, 20, 40, 80, 160]
    svd_err = []
    for k in ks:
        omega = rng.standard_normal((nn, k)) / np.sqrt(k)
        Q, _ = np.linalg.qr(M @ omega)          # 近似张成 M 的列空间
        Bmat = Q.T @ M                          # 小矩阵 k x nn
        svd_err.append(np.linalg.norm(M - Q @ Bmat, 'fro') / fro)
    print(f'[3] 随机 SVD：k=10 相对误差={svd_err[1]:.4e}，'
          f'k=40={svd_err[3]:.4e}，k=160={svd_err[-1]:.2e}（M 秩={rank}）')

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

    ax = axes[0]
    ax.semilogx(n_list, mean_err, 'o-', color='#2b6cb0', lw=1.8, label='mean')
    ax.semilogx(n_list, max_err, 's-', color='#e53e3e', lw=1.8, label='max')
    ax.semilogx(n_list, np.minimum(eps_pred, 1.0), '--', color='#718096',
                lw=1.2, label='JL bound $\\sqrt{24\\ln N/n}$')
    ax.set(xlabel='target dimension $n$', ylabel='relative distance error',
           title=f'(A) Random projection, $m={m}$, $N={N}$')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.scatter(true_cos[iu], bin_cos[iu], s=4, alpha=0.25, color='#2b6cb0')
    ax.plot([-1, 1], [-1, 1], 'r--', lw=1.2, label='$y=x$')
    ax.set(xlabel='true $\\cos(v_i,v_j)$', ylabel='cos of sign hash',
           title=f'(B) LSH: sign$(Av)$, $n={n_hash}$')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.loglog(ks, svd_err, 'o-', color='#48bb78', lw=1.8)
    ax.axvline(rank, color='#e53e3e', ls=':', lw=1.2,
               label=f'rank={rank}')
    ax.set(xlabel='sketch size $k$',
           ylabel='$\\|M-QQ^\\top M\\|_F/\\|M\\|_F$',
           title='(C) Randomized SVD (range finder)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_00_10_jl_application.png', dpi=150, bbox_inches='tight')
    print('[4] 图已保存：fig_00_10_jl_application.png')


if __name__ == '__main__':
    main()
