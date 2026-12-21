"""
msign 的导数：从 M = O M^T O 到 Sylvester 方程与 mcsgn 分块求解
参考：苏剑林《msign的导数》 https://spaces.ac.cn/archives/11025

对 O = msign(M)，记 C = ∇_O L，则 ∇_M L = X - O X^T O，
其中 X 满足 Sylvester 方程  (M O^T) X + X (O^T M) = C。
本脚本比较三种解法：SVD 显式解、mcsgn 分块解、有限差分。
运行：python ch06_msign_derivative.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_sylvester

rng = np.random.default_rng(2025)


def msign(X):
    U, _, Vh = np.linalg.svd(X, full_matrices=False)
    return U @ Vh


def mcsgn(X):
    """方阵矩阵符号函数：把特征值压到 ±1（相似不变）。"""
    w, P = np.linalg.eig(X)
    return np.real(P @ np.diag(np.sign(np.real(w))) @ np.linalg.inv(P))


def make_matrix(n, cond=50.0):
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0, -np.log10(cond), n)
    return U @ np.diag(s) @ V.T


def scalar_loss(M, C):
    return float(np.sum(C * msign(M)))


n = 8
M = make_matrix(n)
U, s, Vh = np.linalg.svd(M)
O = U @ Vh
C = rng.standard_normal((n, n))
A, B = M @ O.T, O.T @ M

# 1) SVD 显式解：X = U [ (U^T C V) / (σ_i + σ_j) ] V^T
Y = (U.T @ C @ Vh.T) / (s[:, None] + s[None, :])
X_svd = U @ Y @ Vh
X_ref = solve_sylvester(A, B, C)

# 2) mcsgn 分块解：mcsgn([[A, -C], [0, -B]]) = [[I, -2X], [0, -I]]
blk = np.block([[A, -C], [np.zeros((n, n)), -B]])
MC = mcsgn(blk)
X_blk = -0.5 * MC[:n, n:]

res_svd = np.linalg.norm(A @ X_svd + X_svd @ B - C) / np.linalg.norm(C)
res_blk = np.linalg.norm(A @ X_blk + X_blk @ B - C) / np.linalg.norm(C)
blk_form = np.linalg.norm(MC - np.block([[np.eye(n), -2 * X_ref],
                                         [np.zeros((n, n)), -np.eye(n)]]))

# 3) 梯度公式与有限差分
G_ana = X_ref - O @ X_ref.T @ O
hs = np.logspace(-2, -7, 6)
fd_err = []
for h in hs:
    G_fd = np.zeros_like(M)
    for i in range(n):
        for j in range(n):
            E = np.zeros_like(M)
            E[i, j] = h
            G_fd[i, j] = (scalar_loss(M + E, C) - scalar_loss(M - E, C)) / (2 * h)
    fd_err.append(np.linalg.norm(G_fd - G_ana) / np.linalg.norm(G_ana))

print("Sylvester 相对残差（SVD 解） : %.2e" % res_svd)
print("Sylvester 相对残差（mcsgn 解）: %.2e" % res_blk)
print("mcsgn 分块结构误差            : %.2e" % blk_form)
print("梯度解析解 vs 有限差分(h=1e-6): %.2e" % fd_err[-2])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
labels = ["SVD", "mcsgn block", "grad vs FD"]
vals = [res_svd, res_blk, fd_err[-2]]
ax.bar(labels, np.maximum(vals, 1e-16), color=["#4C72B0", "#55A868", "#C44E52"])
ax.set_yscale("log")
ax.set_ylabel("relative error")
ax.set_title("Three checks of the msign derivative")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ax.loglog(hs, np.maximum(fd_err, 1e-16), "o-")
ax.set_xlabel("finite-difference step h")
ax.set_ylabel("relative gradient error")
ax.set_title("Central difference converges to analytic gradient")
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("fig_05_06_msign_derivative.png", dpi=150)
print("图已保存：fig_05_06_msign_derivative.png")
