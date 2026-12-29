"""3.1.7 PiPNN：随机球切分 + 叶内全对比较的建图过程小规模模拟。
来源 https://huggingface.co/blog/lucifertrj/pipnn-in-practice-understanding-faster-vector-inde"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(5)
N, D, NC = 2400, 16, 24
centers = rng.normal(0, 1.0, (NC, D))
X = (centers[rng.integers(0, NC, N)] + rng.normal(0, 0.55, (N, D))).astype(np.float64)
# 真实 10 近邻（全对距离）
G = X @ X.T
sq = (X * X).sum(1)
D2 = sq[:, None] + sq[None, :] - 2 * G
np.fill_diagonal(D2, np.inf)
true_nn = np.argsort(D2, axis=1)[:, :10]


def carve(idx, L, c, rng, leaves, depth=0):
    """递归随机球切分：每个点分配到最近的 c 个随机 leader，组内点数超 L 再切。"""
    n = len(idx)
    if n <= L:
        leaves.append(idx)
        return
    nl = int(np.ceil(n / (0.55 * L)))
    nl = max(2, min(nl, n))
    leaders = rng.choice(idx, nl, replace=False)
    d2 = ((X[idx][:, None, :] - X[leaders][None, :, :]) ** 2).sum(-1)
    order = np.argpartition(d2, kth=min(c, nl) - 1, axis=1)[:, :min(c, nl)]
    for j in range(nl):
        members = idx[(order == j).any(1)]
        if len(members) < 2:
            continue
        if len(members) >= n:                      # 退化：全部点都被分进同一组
            members = idx[order[:, 0] == j]
            if len(members) >= n:
                leaves.append(idx[:L])
                leaves.append(idx[L:])
                continue
        carve(members, L, c, rng, leaves, depth + 1)


def evaluate(L, c, seed=0):
    r = np.random.default_rng(seed)
    leaves = []
    carve(np.arange(N), L, c, r, leaves)
    pairs = sum(len(lf) * (len(lf) - 1) // 2 for lf in leaves)
    work = pairs / (N * (N - 1) / 2)
    member = [[] for _ in range(N)]
    for li, lf in enumerate(leaves):
        for i in lf:
            member[i].append(li)
    hit = 0
    for i in range(N):
        cand = set()
        for li in member[i]:
            cand.update(leaves[li].tolist())
        cand.discard(i)
        hit += sum(1 for j in true_nn[i] if j in cand)
    recall = hit / (N * 10)
    return recall, work, len(leaves)


Ls = [32, 64, 128, 256]
res = {}
for c in (1, 2, 3):
    res[c] = np.array([evaluate(L, c)[:2] for L in Ls])
    print('c=%d' % c, 'recall', np.round(res[c][:, 0], 3).tolist(), 'work', np.round(res[c][:, 1], 3).tolist())
for L in Ls:
    print('L=%d leaves(c=1)=' % L, evaluate(L, 1)[2])

fig, axes = plt.subplots(1, 3, figsize=(12.6, 4), layout='constrained')
ax = axes[0]
for c, col in zip((1, 2, 3), ['#95a5a6', '#166075', '#db753a']):
    ax.plot(Ls, res[c][:, 0], 'o-', color=col, label=f'c={c} leaders/point')
ax.set(xlabel='leaf size cap L', ylabel='candidate recall@10', ylim=(0, 1.02),
       title='Overlapping leaves recover true neighbours')
ax.legend(fontsize=8); ax.grid(alpha=.2)

ax = axes[1]
for c, col in zip((1, 2, 3), ['#95a5a6', '#166075', '#db753a']):
    ax.plot(Ls, res[c][:, 1], 's-', color=col, label=f'c={c}')
ax.set(xlabel='leaf size cap L', ylabel='pair evaluations / all pairs',
       title='Work of pairwise comparison')
ax.legend(fontsize=8); ax.grid(alpha=.2)

ax = axes[2]
for c, col in zip((1, 2, 3), ['#95a5a6', '#166075', '#db753a']):
    ax.plot(res[c][:, 1], res[c][:, 0], 'o-', color=col, label=f'c={c}')
    for L, (rec, wk) in zip(Ls, res[c]):
        ax.annotate(str(L), (wk, rec), textcoords='offset points', xytext=(3, -8), fontsize=7)
ax.set(xlabel='work fraction (log scale)', ylabel='recall@10', xscale='log',
       title='Recall vs work (labels: L)')
ax.legend(fontsize=8); ax.grid(alpha=.2, which='both')

for a in axes:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_08_11_pipnn_build.png'), dpi=150)
print('saved fig_08_11_pipnn_build.png')
