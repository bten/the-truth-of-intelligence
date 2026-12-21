"""SVD 的导数与 msign 的解析梯度，用有限差分校验。

参考：https://spaces.ac.cn/archives/10878
"""
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(7)
n = 6

# 构造对称正定、奇异值互异的矩阵
A = np.random.randn(n, n)
W = A @ A.T + 0.5 * np.eye(n)
U, s, Vt = np.linalg.svd(W)
V = Vt.T

C = np.random.randn(n, n)


def loss(Wmat):
    """L = <C, msign(W)> = <C, U V^T>."""
    Uu, ss, Vvt = np.linalg.svd(Wmat)
    return np.sum(C * (Uu @ Vvt))


# 解析梯度：nabla_W L = 2 U (G * [U^T C V]_skew) V^T, G_ij = 1/(s_i+s_j)
G = 1.0 / (s[:, None] + s[None, :])
M = U.T @ C @ V
skew = 0.5 * (M - M.T)
grad = 2.0 * U @ (G * skew) @ V.T

# 有限差分
eps = 1e-6
grad_fd = np.zeros_like(W)
for i in range(n):
    for j in range(n):
        E = np.zeros_like(W)
        E[i, j] = eps
        grad_fd[i, j] = (loss(W + E) - loss(W - E)) / (2 * eps)

rel = np.linalg.norm(grad - grad_fd) / np.linalg.norm(grad_fd)
print(f"msign gradient relative error: {rel:.3e}")

# 校验 d sigma_i = u_i^T dW v_i
i = 0
dW = np.random.randn(n, n)
dW = (dW + dW.T) / 2
ds_analytic = U[:, i] @ dW @ V[:, i]
h = 1e-7
ds_fd = (np.linalg.svd(W + h * dW, compute_uv=False)[i]
         - np.linalg.svd(W - h * dW, compute_uv=False)[i]) / (2 * h)
print(f"d sigma_1 analytic = {ds_analytic:.9f}, finite-diff = {ds_fd:.9f}, "
      f"rel err = {abs(ds_analytic - ds_fd) / abs(ds_fd):.3e}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].semilogy(s, "o-")
axes[0].set_title("singular values")
axes[0].set_xlabel("index")
axes[0].grid(alpha=0.3)

im = axes[1].imshow(grad, cmap="coolwarm")
axes[1].set_title("analytic gradient")
plt.colorbar(im, ax=axes[1])

im = axes[2].imshow(grad_fd, cmap="coolwarm")
axes[2].set_title("finite-difference gradient")
plt.colorbar(im, ax=axes[2])

plt.tight_layout()
plt.savefig("fig_04_17_svd_derivative.png", dpi=150)
print("saved fig_04_17_svd_derivative.png")
