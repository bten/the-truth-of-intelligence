"""
用 msign 计算 mclip（上）：把奇异值裁剪看成谱范数球的投影
参考：苏剑林《通过msign来计算奇异值裁剪mclip（上）》
      https://spaces.ac.cn/archives/11006

核心恒等式：
  2 mclip(M) = M + msign(M) + (I - M msign(M)^T) msign(M - msign(M))
  mstep(M)   = [msign(M) + msign(M - msign(M))] / 2
  U Σ^{2n}   V^T = msign(M)(M^T M)^n,   U Σ^{2n+1} V^T = M(M^T M)^n
运行：python ch06_mclip_msign_upper.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)


def msign(X):
    U, _, Vh = np.linalg.svd(X, full_matrices=False)
    return U @ Vh


def svd_parts(X):
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    return U, s, Vh


def rand_matrix(n, m, smax=4.0, smin=0.15):
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((m, m)))
    r = min(n, m)
    s = np.linspace(smax, smin, r)
    return U[:, :r] @ np.diag(s) @ V[:, :r].T


# ---------- 矩形矩阵：mclip 与 mstep ----------
M = rand_matrix(7, 5)
U, s, Vh = svd_parts(M)
ms = msign(M)
I = np.eye(M.shape[0])
mclip_exact = U @ np.diag(np.clip(s, 0, 1)) @ Vh

mclip_formula = 0.5 * (M + ms + (I - M @ ms.T) @ msign(M - ms))
mstep_exact = U @ np.diag((s >= 1).astype(float)) @ Vh
mstep_formula = 0.5 * (ms + msign(M - ms))

err_clip = np.linalg.norm(mclip_formula - mclip_exact) / np.linalg.norm(mclip_exact)
err_step = np.linalg.norm(mstep_formula - mstep_exact) / np.linalg.norm(mstep_exact)

# ---------- 方阵：任意多项式的奇异值函数 ----------
S = rand_matrix(6, 6, smax=2.0, smin=0.3)
Us, ss, Vhs = svd_parts(S)
coef = [0.30, -0.50, 0.80, -0.20, 0.40]          # c0 + c1 x + c2 x^2 + c3 x^3 + c4 x^4
f = lambda x: coef[0] + coef[1] * x + coef[2] * x**2 + coef[3] * x**3 + coef[4] * x**4
G = S.T @ S
poly_formula = (coef[0] * msign(S) + coef[2] * msign(S) @ G + coef[4] * msign(S) @ G @ G
                + coef[1] * S + coef[3] * S @ G)
poly_exact = Us @ np.diag(f(ss)) @ Vhs
err_poly = np.linalg.norm(poly_formula - poly_exact) / np.linalg.norm(poly_exact)

# ---------- 投影性质：谱范数 ≤ 1 且最接近原矩阵 ----------
# 随机构造一个谱范数 ≤ 1 的对照矩阵
X = rand_matrix(7, 5, smax=3.0, smin=0.1)
Ux, sx, Vhx = svd_parts(X)
X /= max(sx.max(), 1.0)
d_clip = np.linalg.norm(M - mclip_exact)
d_rand = np.linalg.norm(M - X)
norm_clip = np.linalg.norm(mclip_exact, 2)

print("mclip 两项公式相对误差 : %.2e" % err_clip)
print("mstep 两项公式相对误差 : %.2e" % err_step)
print("任意多项式重构相对误差 : %.2e" % err_poly)
print("投影后谱范数 = %.6f（≤1），距离比 d_clip/d_rand = %.4f" % (norm_clip, d_clip / d_rand))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
grid = np.linspace(0, 4, 400)
ax.plot(grid, grid, "--", color="gray", label="identity")
ax.plot(grid, np.clip(grid, 0, 1), label="clip(x,0,1)")
ax.plot(grid, (grid >= 1).astype(float), label="step(x-1)")
ax.plot(grid, np.clip(f(grid), -1, 3), alpha=0.7, label="polynomial f")
ax.set_xlabel("singular value")
ax.set_ylabel("mapped value")
ax.set_title("Scalar functions behind mclip / mstep / polynomial")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
names = ["mclip", "mstep", "poly"]
vals = [err_clip, err_step, err_poly]
ax.bar(names, np.maximum(vals, 1e-16), color=["#4C72B0", "#55A868", "#C44E52"])
ax.set_yscale("log")
ax.set_ylabel("relative error")
ax.set_title("msign-based formulas reproduce SVD results")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("fig_05_06_mclip_msign_upper.png", dpi=150)
print("图已保存：fig_05_06_mclip_msign_upper.png")
