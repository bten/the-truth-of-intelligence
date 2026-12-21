"""比较几种有效秩（effective rank）定义在幂律谱矩阵上的行为。

参考：https://spaces.ac.cn/archives/10847
"""
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)


def make_matrix(n, alpha):
    """奇异值按 i^{-alpha} 衰减的随机矩阵。"""
    s = np.arange(1, n + 1, dtype=float) ** (-alpha)
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    R, _ = np.linalg.qr(np.random.randn(n, n))
    return Q @ np.diag(s) @ R.T


def eranks(M):
    s = np.linalg.svd(M, compute_uv=False)
    s = s[s > 0]
    rank = len(s)
    er_nuclear = s.sum() / s[0]                      # ||M||_* / ||M||_2
    er_stable = (s ** 2).sum() / s[0] ** 2           # ||M||_F^2 / ||M||_2^2
    p = s / s.sum()
    entropy = -(p * np.log(p)).sum()
    er_entropy = np.exp(entropy)                     # exp(H(p))
    er_sparse = (s.sum() ** 2) / (s ** 2).sum()      # (sum s)^2 / sum s^2
    return rank, er_nuclear, er_stable, er_entropy, er_sparse


n = 80
print("alpha  rank  nuclear  stable  entropy  sparse")
for alpha in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]:
    vals = eranks(make_matrix(n, alpha))
    print(f"{alpha:4.1f}  {vals[0]:4d}  {vals[1]:7.3f}  {vals[2]:6.3f}  "
          f"{vals[3]:7.3f}  {vals[4]:6.3f}")

print("identity:", np.round(eranks(np.eye(n)), 6))
r1 = np.outer(np.random.randn(n), np.random.randn(n))
print("rank-one:", np.round(eranks(r1), 6))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

M = make_matrix(n, 1.0)
s = np.linalg.svd(M, compute_uv=False)
axes[0].semilogy(s, "o-")
axes[0].set_title("power-law spectrum (alpha=1)")
axes[0].set_xlabel("index")
axes[0].grid(alpha=0.3)

xs = []
for alpha in np.linspace(0, 6, 25):
    vals = eranks(make_matrix(n, alpha))
    xs.append((alpha, vals[1], vals[2], vals[3], vals[4]))
xs = np.array(xs)
for k, label in zip(range(1, 5), ["nuclear", "stable", "entropy", "sparse"]):
    axes[1].plot(xs[:, 0], xs[:, k], "o-", ms=3, label=label)
axes[1].set_xlabel("alpha")
axes[1].set_ylabel("effective rank")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_04_17_effective_rank.png", dpi=150)
print("saved fig_04_17_effective_rank.png")
