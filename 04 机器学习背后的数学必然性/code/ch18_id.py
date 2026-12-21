"""ID：列驱 QR 的骨架列、系数界与误差。

参考：https://spaces.ac.cn/archives/10501
"""
import itertools

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import qr

np.random.seed(4)

n, m, k = 80, 100, 5
M0 = np.random.randn(n, k) @ np.random.randn(k, m)
M = M0 + 0.02 * np.random.randn(n, m)
U, s, Vt = np.linalg.svd(M, full_matrices=False)
Mnorm = np.linalg.norm(M)


def svd_err(r):
    return np.linalg.norm((U[:, :r] * s[:r]) @ Vt[:r] - M) / Mnorm


def id_err(r, perm, mat=None):
    mat = M if mat is None else mat
    Q, R = qr(mat[:, perm], mode="economic")
    C = mat[:, perm[:r]]
    Z = np.hstack([np.eye(r), np.linalg.solve(R[:r, :r], R[:r, r:])])
    full = np.zeros((r, mat.shape[1]))
    full[:, perm] = Z
    return np.linalg.norm(C @ full - mat) / np.linalg.norm(mat), np.abs(Z).max(), C, full, Z


Q, R, piv = qr(M, pivoting=True, mode="economic")
print(" r  relF(SVD)  relF(ID)  ratio   max|Z|")
rows = []
for r in range(1, k + 3):
    e_svd = svd_err(r)
    e_id, zmax, _, _, _ = id_err(r, piv)
    rows.append((r, e_svd, e_id, zmax))
    print("%2d  %.6f   %.6f  %.4f  %.4f" % (r, e_svd, e_id, e_id / e_svd, zmax))

# 精确低秩矩阵：ID 在 r=rank 时精确重建
Q0, R0, piv0 = qr(M0, pivoting=True, mode="economic")
e_exact, zmax_exact, C, Z, Zp = id_err(k, piv0, M0)
print("rank-%d noiseless: rel err=%.3e  max|Z|=%.4f" % (k, e_exact, zmax_exact))
print("Z leading block identity deviation: %.3e" % np.abs(Zp[:, :k] - np.eye(k)).max())
print("coeff bound |Z|<=2 satisfied:", bool(zmax_exact <= 2.0))
print("Gu-Eisenstat bound sqrt(1+r(m-r))*sigma_{r+1} / ||M|| = %.6f" % (
    np.sqrt(1 + r * (m - r)) * s[r] / Mnorm))

# 小规模精确枚举，比较列驱 QR 与全局最优选列
np.random.seed(5)
n2, m2, r2 = 30, 20, 3
M2 = np.random.randn(n2, r2) @ np.random.randn(r2, m2) + 0.02 * np.random.randn(n2, m2)
best, bestS = np.inf, None
for S in itertools.combinations(range(m2), r2):
    C2 = M2[:, list(S)]
    e = np.linalg.norm(C2 @ np.linalg.pinv(C2) @ M2 - M2) / np.linalg.norm(M2)
    if e < best:
        best, bestS = e, S
Q2, R2, piv2 = qr(M2, pivoting=True, mode="economic")
Cq = M2[:, piv2[:r2]]
eq = np.linalg.norm(Cq @ np.linalg.pinv(Cq) @ M2 - M2) / np.linalg.norm(M2)
print("small case: pivoted-QR err=%.6f  exact best=%.6f  ratio=%.4f" % (eq, best, eq / best))
print("pivoted columns:", sorted(piv2[:r2]), " exact columns:", bestS)

# 随机选列平均（固定 r=k 以便与 ID 比较）
rnd = []
for _ in range(500):
    S = np.random.choice(m, k, replace=False)
    C3 = M[:, S]
    rnd.append(np.linalg.norm(C3 @ np.linalg.pinv(C3) @ M - M) / Mnorm)
print("random columns mean err (r=%d): %.6f" % (k, np.mean(rnd)))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].semilogy(np.arange(1, len(s) + 1), s, "o-")
axes[0].axvline(k + 0.5, color="r", ls="--", lw=1)
axes[0].set_title("singular values")
axes[0].set_xlabel("index")
axes[0].grid(alpha=0.3)

rs = [row[0] for row in rows]
axes[1].semilogy(rs, [row[1] for row in rows], "k-o", label="SVD")
axes[1].semilogy(rs, [row[2] for row in rows], "b-o", label="ID (pivoted QR)")
axes[1].axhline(np.mean(rnd), color="r", ls="--", label="random columns")
axes[1].set_xlabel("r")
axes[1].set_ylabel("relative F error")
axes[1].legend()
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_04_18_id.png", dpi=150)
print("saved fig_04_18_id.png")
