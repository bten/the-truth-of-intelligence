"""伪逆：Penrose 四条件、岭极限与最小范数解。

参考：https://spaces.ac.cn/archives/10366
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(0)

# 1. Penrose 四条件（满列秩 A）
n, r = 9, 5
A = np.random.randn(n, r) @ np.random.randn(r, r)
Ap = np.linalg.pinv(A)
res = [
    np.linalg.norm(A @ Ap @ A - A),
    np.linalg.norm(Ap @ A @ Ap - Ap),
    np.linalg.norm((A @ Ap).T - A @ Ap),
    np.linalg.norm((Ap @ A).T - Ap @ A),
]
print("Penrose residuals:", ["%.3e" % x for x in res])

# 2. 方阵可逆时伪逆退化为逆
B = np.random.randn(6, 6)
print("inv vs pinv rel err: %.3e" % (
    np.linalg.norm(np.linalg.pinv(B) - np.linalg.inv(B)) / np.linalg.norm(np.linalg.inv(B))))

# 3. AA† 是列空间投影而非单位阵
Adef = np.random.randn(10, 3) @ np.random.randn(3, 6)
Ad = np.linalg.pinv(Adef)
print("rank(A_def) =", np.linalg.matrix_rank(Adef))
print("||A A+ - I||_F = %.6f  sqrt(n-rank) = %.6f" % (
    np.linalg.norm(Adef @ Ad - np.eye(10)), np.sqrt(10 - 3)))

# 4. 岭极限 A† = lim (A^T A + eps I)^-1 A^T
eps_list = [1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
errs = []
for eps in eps_list:
    Ar = np.linalg.solve(Adef.T @ Adef + eps * np.eye(6), Adef.T)
    errs.append(np.linalg.norm(Ar - Ad) / np.linalg.norm(Ad))
    print("eps=%.0e  rel_err=%.3e" % (eps, errs[-1]))

# 5. 最小范数：任意解 = A†b + 零空间向量
b = np.random.randn(10)
x = Ad @ b
Ua, sa, Va = np.linalg.svd(Adef)
vnull = Va[-1]  # A vnull = 0
x_alt = x + 1.0 * vnull
print("residual norm: x=%.3e  x_alt=%.3e" % (
    np.linalg.norm(Adef @ x - b), np.linalg.norm(Adef @ x_alt - b)))
print("norm: ||x||=%.6f  ||x_alt||=%.6f" % (np.linalg.norm(x), np.linalg.norm(x_alt)))
print("|x . v_null| = %.3e" % abs(x @ vnull))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].semilogy(sa, "o-")
axes[0].set_title("singular values of rank-deficient A")
axes[0].set_xlabel("index")
axes[0].grid(alpha=0.3)

axes[1].loglog(eps_list, errs, "o-")
axes[1].set_title("ridge limit: relative error vs epsilon")
axes[1].set_xlabel("epsilon")
axes[1].set_ylabel("||ridge(A) - pinv(A)|| / ||pinv(A)||")
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_04_18_pseudoinverse.png", dpi=150)
print("saved fig_04_18_pseudoinverse.png")
