"""CUR 分解：杠杆分数选行列 vs 随机选行列。

参考：https://spaces.ac.cn/archives/10662
"""
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(3)

n, m, gamma = 50, 60, 5
A = np.random.randn(n, gamma)
B = np.random.randn(gamma, m)
M = A @ B + 0.05 * np.random.randn(n, m)

U, s, Vt = np.linalg.svd(M, full_matrices=False)
V = Vt.T


def cur_error(r, mode="leverage"):
    if mode == "leverage":
        col_score = (V[:, :gamma] ** 2).sum(axis=1)
        row_score = (U[:, :gamma] ** 2).sum(axis=1)
        cols = np.argsort(col_score)[-r:]
        rows = np.argsort(row_score)[-r:]
    else:
        cols = np.random.choice(m, r, replace=False)
        rows = np.random.choice(n, r, replace=False)

    C = M[:, cols]
    R = M[rows, :]
    Uc = np.linalg.pinv(C) @ M @ np.linalg.pinv(R)
    return np.linalg.norm(C @ Uc @ R - M) / np.linalg.norm(M), cols, rows


def svd_error(r):
    Ur = U[:, :r]
    sr = s[:r]
    Vr = V[:, :r]
    return np.linalg.norm((Ur * sr) @ Vr.T - M) / np.linalg.norm(M)


rs = list(range(1, gamma + 1))
sv = [svd_error(r) for r in rs]
lev = [cur_error(r, "leverage")[0] for r in rs]
rnd = [cur_error(r, "random")[0] for r in rs]

print("r  svd_err  leverage_CUR  random_CUR")
for r, a, b, c in zip(rs, sv, lev, rnd):
    print(f"{r}  {a:.6f}  {b:.6f}  {c:.6f}")

print("column leverage scores sum:", (V[:, :gamma] ** 2).sum())
print("row leverage scores sum:", (U[:, :gamma] ** 2).sum())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].semilogy(s, "o-")
axes[0].set_title("singular values of M")
axes[0].set_xlabel("index")
axes[0].grid(alpha=0.3)

axes[1].plot(rs, sv, "k-o", label="SVD")
axes[1].plot(rs, lev, "b-o", label="CUR leverage")
axes[1].plot(rs, rnd, "r--o", label="CUR random")
axes[1].set_xlabel("r")
axes[1].set_ylabel("relative error")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_04_18_cur.png", dpi=150)
print("saved fig_04_18_cur.png")
