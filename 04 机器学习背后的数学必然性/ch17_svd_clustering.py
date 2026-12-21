# -*- coding: utf-8 -*-
"""ch17_svd_clustering.py

核验“SVD 为什么意味着聚类”：
1. 非负矩阵 M 的行归一化给出转移概率 P(B|A)，块模型下它的秩不超过
   行类数 x 列类数，截断 SVD 就是这一低秩结构的最大似然近似；
2. 把行向量投到前 k 个左奇异向量张成的空间，k-means 能还原真实行类；
3. 二分图邻接矩阵 [[0,M],[M^T,0]] 的特征值恰为 ±sigma_i，谱聚类与 SVD
   共享同一组左/右奇异向量；
4. W = M M^T 的谱分解给出 NCut 意义下的最优划分。

环境：Python 3.9，numpy + matplotlib（不依赖 scipy / sklearn）。
"""

import itertools
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20170126)


# ----------------------------------------------------------------------------
# 0. 工具：k-means++ 与置换匹配
# ----------------------------------------------------------------------------
def kmeans(X, K, rng, restarts=30, iters=200):
    best_labels = None
    best_inertia = np.inf
    for _ in range(restarts):
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, K):
            d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            prob = d2 / d2.sum()
            centers.append(X[rng.choice(len(X), p=prob)])
        C = np.array(centers)
        labels = None
        for _ in range(iters):
            d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
            new_labels = d.argmin(axis=1)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(K):
                if np.any(labels == k):
                    C[k] = X[labels == k].mean(axis=0)
                else:
                    C[k] = X[np.argmax(d.min(axis=1))]
        inertia = np.sum(np.min(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1))
        if inertia < best_inertia:
            best_inertia, best_labels = inertia, labels.copy()
    return best_labels


def cluster_accuracy(pred, true, K):
    best = 0
    for perm in itertools.permutations(range(K)):
        mapped = np.array([perm[p] for p in pred])
        best = max(best, np.mean(mapped == true))
    return best


def ncut(W, labels):
    total = W.sum()
    val = 0.0
    for k in np.unique(labels):
        idx = labels == k
        cut = W[np.ix_(idx, ~idx)].sum()
        vol = W[idx].sum()
        val += cut / vol
    return val


# ----------------------------------------------------------------------------
# 1. 块模型数据：120 篇文档 x 90 个词，3 个文档类 x 3 个词类
# ----------------------------------------------------------------------------
m, n = 120, 90
K, L = 3, 3
rows_per, cols_per = m // K, n // L
rate = np.array([[9.0, 1.0, 0.6],
                 [0.8, 8.0, 1.2],
                 [0.5, 1.1, 7.5]])

row_true = np.repeat(np.arange(K), rows_per)
col_true = np.repeat(np.arange(L), cols_per)
rate_full = rate[np.ix_(row_true, col_true)]
M = rng.poisson(rate_full).astype(float)

U, s, Vt = np.linalg.svd(M, full_matrices=False)

# 截断 SVD 重构与 Eckart-Young
def rank_k(k):
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k]


rel_err = lambda A, B: np.linalg.norm(A - B, "fro") / np.linalg.norm(A, "fro")
ey_err = max(abs(np.linalg.norm(M - rank_k(k), "fro") - np.sqrt(np.sum(s[k:] ** 2)))
             for k in range(1, 9))

# 理想块均值（oracle）近似
oracle = np.zeros_like(M)
for r in range(K):
    for c in range(L):
        block = M[np.ix_(row_true == r, col_true == c)]
        oracle[np.ix_(row_true == r, col_true == c)] = block.mean()

# 随机 rank-3 近似
Ql, _ = np.linalg.qr(rng.standard_normal((m, 3)))
Qr, _ = np.linalg.qr(rng.standard_normal((n, 3)))
random_rank3 = Ql @ Ql.T @ M @ Qr @ Qr.T

# ----------------------------------------------------------------------------
# 2. 行/列聚类：在前 k 个奇异向量得分上做 k-means
# ----------------------------------------------------------------------------
row_scores = U * s
row_acc = {}
row_labels = {}
for r in (1, 2, 3, 4):
    lab = kmeans(row_scores[:, :r], K, rng)
    row_labels[r] = lab
    row_acc[r] = cluster_accuracy(lab, row_true, K)

col_scores = Vt.T * s
col_lab = kmeans(col_scores[:, :L], L, rng)
col_acc = cluster_accuracy(col_lab, col_true, L)

# 直接在全维行向量上聚类（对照：SVD 投影没有丢信息）
row_lab_full = kmeans(M, K, rng)
row_acc_full = cluster_accuracy(row_lab_full, row_true, K)

# ----------------------------------------------------------------------------
# 3. 行归一化：转移概率 P(B|A)，秩 <= L，SVD 即其低秩近似
# ----------------------------------------------------------------------------
P = M / M.sum(axis=1, keepdims=True)
Up, sp, Vtp = np.linalg.svd(P, full_matrices=False)
P3 = Up[:, :3] @ np.diag(sp[:3]) @ Vtp[:3]
P3_drift = np.max(np.abs(P3.sum(axis=1) - 1.0))
P_rel_err = rel_err(P, P3)
row_lab_P = kmeans(Up[:, :3] * sp[:3], K, rng)
row_acc_P = cluster_accuracy(row_lab_P, row_true, K)

# ----------------------------------------------------------------------------
# 4. 二分图：邻接矩阵的特征值 = ±sigma_i
# ----------------------------------------------------------------------------
Adj = np.block([[np.zeros((m, m)), M], [M.T, np.zeros((n, n))]])
eig = np.linalg.eigvalsh(Adj)
eig_sorted = np.sort(eig)[::-1]
eig_pos = eig_sorted[:6]
eig_neg = eig_sorted[::-1][:6]
bipartite_err = 0.0
for i in range(3):
    bipartite_err = max(bipartite_err, abs(eig_pos[i] - s[i]))
    bipartite_err = max(bipartite_err, abs(-eig_neg[i] - s[i]))

# ----------------------------------------------------------------------------
# 5. W = M M^T：谱聚类与左奇异向量同源，NCut 对照
# ----------------------------------------------------------------------------
W = M @ M.T
w_eigval, w_eigvec = np.linalg.eigh(W)
order = np.argsort(w_eigval)[::-1]
w_eigval, w_eigvec = w_eigval[order], w_eigvec[:, order]
Q1 = np.linalg.qr(w_eigvec[:, :3])[0]
Q2 = np.linalg.qr(U[:, :3])[0]
principal_cos = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
max_angle_deg = np.degrees(np.arccos(np.clip(principal_cos.min(), -1.0, 1.0)))

ncut_true = ncut(W, row_true)
ncut_svd = ncut(W, row_labels[3])
rng_lab = rng.integers(0, K, size=m)
ncut_rand = ncut(W, rng_lab)

# 邻接重构：块结构在热图上是否可见
row_order = np.argsort(row_true)
col_order = np.argsort(col_true)
M_sorted = M[np.ix_(row_order, col_order)]

print("=== ch17_svd_clustering.py ===")
print("[奇异值] " + ", ".join("%.4f" % v for v in s[:6]))
print("[Eckart-Young] max |sqrt(sum sigma_i^2) - ||M-M_k||_F| = %.3e" % ey_err)
print("[rank-3] 截断 SVD 相对误差 = %.6f, 随机 rank-3 = %.6f"
      % (rel_err(M, rank_k(3)), rel_err(M, random_rank3)))
print("[rank-3] oracle 块均值相对误差 = %.6f" % rel_err(M, oracle))
print("[行聚类] r=1/2/3/4 准确率 = %.4f / %.4f / %.4f / %.4f"
      % (row_acc[1], row_acc[2], row_acc[3], row_acc[4]))
print("[行聚类] 全维 k-means 准确率 = %.4f" % row_acc_full)
print("[列聚类] l=3 准确率 = %.4f" % col_acc)
print("[转移矩阵] 行和为 1 的最大偏差 = %.3e" % np.max(np.abs(P.sum(axis=1) - 1.0)))
print("[转移矩阵] P 的 rank-3 相对误差 = %.6f, 行和漂移 = %.3e"
      % (P_rel_err, P3_drift))
print("[转移矩阵] P 上的行聚类准确率 = %.4f" % row_acc_P)
print("[二分图] max |eigenvalue - (+/-sigma_i)| = %.3e" % bipartite_err)
print("[W=MM^T] 特征值 %s" % np.round(w_eigval[:4], 4))
print("[W=MM^T] 与 U 的前 3 维最大主角度 = %.3e 度" % max_angle_deg)
print("[NCut] 真实划分 = %.6f, SVD 划分 = %.6f, 随机划分 = %.6f"
      % (ncut_true, ncut_svd, ncut_rand))
print("[压缩] mn = %d, (m+n)k = %d, 压缩比 = %.3f"
      % (m * n, (m + n) * 3, m * n / ((m + n) * 3)))

# ----------------------------------------------------------------------------
# 6. 图
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))

ax = axes[0, 0]
ax.semilogy(np.arange(1, 16), s[:15], "o-", color="navy", ms=4, lw=1.6)
ax.axvline(3.5, color="crimson", ls="--", lw=1.4, label="秩上界 $kl=3$")
ax.set_title("奇异值谱：3 个块方向 + 噪声尾巴", fontsize=12)
ax.set_xlabel("序号 $i$", fontsize=11)
ax.set_ylabel("$\\sigma_i$", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, which="both")

ax = axes[0, 1]
colors = ["navy", "seagreen", "crimson"]
for r in range(K):
    idx = row_true == r
    ax.scatter(row_scores[idx, 0], row_scores[idx, 1], s=26,
               color=colors[r], alpha=0.75, label="类 %d" % (r + 1))
ax.set_title("行向量在前两个左奇异方向的投影", fontsize=12)
ax.set_xlabel("得分 $s_1u_{i1}$", fontsize=11)
ax.set_ylabel("得分 $s_2u_{i2}$", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
im = ax.imshow(M_sorted, aspect="auto", cmap="viridis", interpolation="nearest")
ax.set_title("按真实类重排后的 $M$：块结构", fontsize=12)
ax.set_xlabel("列（词，按类重排）", fontsize=11)
ax.set_ylabel("行（文档，按类重排）", fontsize=11)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ax = axes[1, 1]
names = ["$r=1$", "$r=2$", "$r=3$", "$r=4$"]
accs = [row_acc[r] for r in (1, 2, 3, 4)]
ax.bar(range(4), accs, color="navy", alpha=0.75, label="SVD + k-means")
ax.bar([4.6], [col_acc], width=0.8, color="seagreen", alpha=0.75, label="列聚类 $l=3$")
ax.axhline(1.0 / K, color="gray", ls=":", lw=1.4, label="随机猜测")
ax.set_xticks(list(range(4)) + [4.6])
ax.set_xticklabels(names + ["列"])
ax.set_ylim(0.0, 1.08)
ax.set_title("保留秩 $r$ 与聚类准确率", fontsize=12)
ax.set_ylabel("准确率", fontsize=11)
ax.legend(fontsize=9, loc="lower right")
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
fig_path = os.path.join(OUT, "fig_04_17_svd_clustering.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print("[图片] 已保存:", fig_path)
