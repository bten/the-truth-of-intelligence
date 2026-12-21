"""
从标准 Attention 到稀疏 Attention：带状、跨步与图的直径 —— 数值验证
参考：苏剑林《为节约而生：从标准Attention到稀疏Attention》 https://spaces.ac.cn/archives/6853

对长度 n 的序列，标准自注意力要计算 n² 个 token 对。稀疏注意力把关联
限制在一个稀疏图上：局部（Local）保留 |i-j|≤k 的带状邻域，膨胀（Atrous）
保留 i-j 为 k 的倍数的跨步邻域，二者并集（Sparse）同时具备“局部紧密、
远程稀疏”。可省的乘加数等于图的边数，而图的连通性决定几层能把信息传遍
全序列：局部图的直径是 ⌈(n-1)/k⌉，局部∪膨胀图的直径只有 2。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import deque


def build_masks(n, k):
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    local = np.abs(i - j) <= k
    atrous = ((i - j) % k == 0)
    return local, atrous, local | atrous


def bfs(adj, src=0):
    n = len(adj)
    dist = -np.ones(n, dtype=int)
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in np.nonzero(adj[u])[0]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def main():
    n, k = 256, 8
    local, atrous, sparse = build_masks(n, k)
    print(f'[1] n=256,k=8：稠密 {n * n}，局部 {local.sum()}，膨胀 {atrous.sum()}，'
          f'并集 {sparse.sum()}，并集/稠密 {sparse.sum() / (n * n):.6f}')

    dl = bfs(local)
    ds = bfs(sparse)
    da = bfs(atrous)
    print(f'[2] 直径：局部 {dl.max()}，并集 {ds.max()}；'
          f'膨胀图从 0 只到达 {(da >= 0).sum()} 个节点（共 {k} 个剩余类）')

    N = 1024
    print('[3] 感受野：n=1024 时 ' + '；'.join(
        f'k={kk}: 交替 {int(np.ceil(np.log(N) / np.log(kk)))} 层 vs 局部 '
        f'{int(np.ceil((N - 1) / (2 * kk)))} 层' for kk in [2, 4, 8]))

    # 随机带状矩阵的秩
    rng = np.random.default_rng(2025)
    n2, k2 = 128, 8
    ii = np.arange(n2)[:, None]
    jj = np.arange(n2)[None, :]
    band = rng.standard_normal((n2, n2)) * (np.abs(ii - jj) <= k2)
    low = rng.standard_normal((n2, 8)) @ rng.standard_normal((8, n2))
    print(f'[4] 128×128 随机带状（带宽 8）的秩 {np.linalg.matrix_rank(band)}，'
          f'秩 8 矩阵的秩 {np.linalg.matrix_rank(low)}——带状不等于低秩')

    ks = np.array([1, 2, 4, 8, 11.3137, 16, 32])
    f = n * (2 * ks + 1) + n * n / ks
    kopt = np.sqrt(n / 2)
    print(f'[5] 边数上界 f(k)=n(2k+1)+n²/k：k=8→{f[3]:.0f}，k=16→{f[5]:.0f}，'
          f'最优 k=√(n/2)={kopt:.4f}→{n * (2 * kopt + 1) + n * n / kopt:.6f}')

    # 图
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    n3, k3 = 64, 8
    l3, a3, s3 = build_masks(n3, k3)
    for ax, mat, title in [
            (axes[0, 0], l3, '(A) Local: banded support'),
            (axes[0, 1], s3, '(B) Sparse: band + stride')]:
        ax.imshow(mat, cmap='Greys', interpolation='nearest')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('key $j$'); ax.set_ylabel('query $i$')

    ax = axes[1, 0]
    ns = np.array([64, 128, 256, 512, 1024])
    ax.loglog(ns, ns ** 2, 'k-', label='dense $n^2$')
    ax.loglog(ns, ns * (2 * k + 1), 'o-', color='#2b6cb0', label='local $n(2k+1)$')
    ax.loglog(ns, ns * (2 * k + 1) + ns ** 2 / k, 's-', color='#e53e3e',
              label='local+atrous')
    ax.loglog(ns, 2.828 * ns ** 1.5, '--', color='#38a169', label='$n^{3/2}$')
    ax.set_xlabel('$n$'); ax.set_ylabel('edges')
    ax.set_title('(C) Sparse attention is $O(n\\sqrt{n})$', fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.3, which='both')

    ax = axes[1, 1]
    ax.plot(np.arange(n), dl, color='#2b6cb0', label='local, diameter %d' % dl.max())
    ax.plot(np.arange(n), ds, color='#e53e3e', label='local+atrous, diameter %d' % ds.max())
    ax.set_xlabel('target node $j$'); ax.set_ylabel('hops from 0')
    ax.set_title('(D) Union graph is a small world', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_05_sparse_attention.png', dpi=150, bbox_inches='tight')
    print('图已保存：fig_07_05_sparse_attention.png')


if __name__ == '__main__':
    main()
