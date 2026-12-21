"""SVD：Eckart–Young–Mirsky 最优低秩近似。

参考：https://spaces.ac.cn/archives/10407
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(1)

n, m, k = 60, 50, 6
M = np.random.randn(n, k) @ np.random.randn(k, m) + 0.03 * np.random.randn(n, m)
U, s, Vt = np.linalg.svd(M, full_matrices=False)
print("shape:", M.shape, " numerical rank:", np.linalg.matrix_rank(M))
print("sigma:", np.round(s[:8], 4))


def svd_approx(r):
    return (U[:, :r] * s[:r]) @ Vt[:r]


print(" r  relF(SVD)  predF      rel2(SVD)  pred2      minRandom/EYM")
rows = []
for r in range(1, k + 1):
    Mr = svd_approx(r)
    eF = np.linalg.norm(M - Mr) / np.linalg.norm(M)
    e2 = np.linalg.norm(M - Mr, 2)
    predF = np.sqrt(np.sum(s[r:] ** 2)) / np.linalg.norm(M)
    pred2 = s[r]
    best = np.inf
    for _ in range(300):
        X = np.random.randn(n, r) @ np.random.randn(r, m)
        best = min(best, np.linalg.norm(M - X))
    ratio = best / np.linalg.norm(M - Mr)
    rows.append((r, eF, e2, best / np.linalg.norm(M), ratio))
    print("%2d  %.6f   %.6f  %.6f  %.6f  %.9f" % (r, eF, predF, e2, pred2, ratio))

# 残差 = 尾部奇异值能量，逐步递减
tail = np.sqrt(np.cumsum(s[::-1] ** 2)[::-1]) / np.linalg.norm(M)
print("tail energy fraction (r=0..6):", np.round(tail[:7], 6))

# 用 SVD 计算伪逆：A† = V Σ† U^T，对秩亏矩阵同样成立
Ar = np.random.randn(10, 3) @ np.random.randn(3, 6)
Ua, sa, Vta = np.linalg.svd(Ar, full_matrices=False)
rank = int((sa > sa[0] * 1e-12).sum())
Ap_svd = Vta[:rank].T @ np.diag(1.0 / sa[:rank]) @ Ua[:, :rank].T
print("numerical rank of 10x6 test matrix:", rank)
print("pinv via SVD vs numpy.pinv rel err: %.3e" % (
    np.linalg.norm(Ap_svd - np.linalg.pinv(Ar)) / np.linalg.norm(np.linalg.pinv(Ar))))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].semilogy(np.arange(1, len(s) + 1), s, "o-")
axes[0].axvline(k + 0.5, color="r", ls="--", lw=1)
axes[0].set_title("singular values (rank 6 signal + noise)")
axes[0].set_xlabel("index")
axes[0].grid(alpha=0.3)

rs = [row[0] for row in rows]
axes[1].semilogy(rs, [row[1] for row in rows], "k-o", label="SVD r-rank")
axes[1].semilogy(rs, [row[3] for row in rows], "r--o", label="best of 300 random rank-r")
axes[1].set_xlabel("r")
axes[1].set_ylabel("relative F error")
axes[1].legend()
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_04_18_svd_lowrank.png", dpi=150)
print("saved fig_04_18_svd_lowrank.png")
