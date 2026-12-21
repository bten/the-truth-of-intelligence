"""SPACES 的 Sparse Softmax：截断到前 k 个 logit 后，到达同一交叉熵所需的间隔变小。

完整交叉熵（目标 t，s_max=s_t）满足
    CE = log sum_i e^{s_i} - s_t >= log(1 + (n-1) e^{s_min-s_max})
若 CE = ln 2，则 s_max - s_min >= log(n-1)。
只保留 top-k 时，求和只有 k 项，同一 CE 只需间隔 log(k-1)。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)


def logsumexp(s):
    m = s.max()
    return m + np.log(np.exp(s - m).sum())


def ce_full(s, t):
    return logsumexp(s) - s[t]


def ce_sparse(s, t, k):
    idx = np.argpartition(-s, k - 1)[:k]
    return logsumexp(s[idx]) - s[t]


n, k, t = 1000, 10, 0
lr, steps = 0.01, 20000

s_full = np.zeros(n)
s_sparse = np.zeros(n)
hist_full, hist_sparse = [], []
full_done = sparse_done = False
gap_full = gap_sparse = None
for _ in range(steps):
    if not full_done:
        p = np.exp(s_full - logsumexp(s_full))
        p[t] -= 1.0
        s_full -= lr * p
        hist_full.append(ce_full(s_full, t))
        if hist_full[-1] <= np.log(2):
            full_done = True
            gap_full = s_full.max() - s_full.min()
    if not sparse_done:
        idx = np.argpartition(-s_sparse, k - 1)[:k]
        ps = np.exp(s_sparse[idx] - logsumexp(s_sparse[idx]))
        g = np.zeros(n)
        g[idx] = ps
        g[t] -= 1.0
        s_sparse -= lr * g
        hist_sparse.append(ce_sparse(s_sparse, t, k))
        if hist_sparse[-1] <= np.log(2):
            sparse_done = True
            gap_sparse = s_sparse.max() - s_sparse.min()
    if full_done and sparse_done:
        break
print(f"n={n}, k={k}: 完整 CE 达到 ln2 时实测间隔={gap_full:.6f}，"
      f"解析 log(n-1)={np.log(n-1):.6f}")
print(f"稀疏 CE 达到 ln2 时实测间隔={gap_sparse:.6f}，"
      f"解析 log(k-1)={np.log(k-1):.6f}")
print(f"两个间隔之差={gap_full-gap_sparse:.6f}")

# k=n 时 sparse 退化为完整 softmax
s = rng.normal(0, 3, 50)
print(f"k=n 时两种 CE 的最大偏差={abs(ce_full(s, 3)-ce_sparse(s, 3, 50)):.3e}")

# 梯度稀疏度
idx = np.argpartition(-s_sparse, k - 1)[:k]
ps = np.exp(s_sparse[idx] - logsumexp(s_sparse[idx]))
g = np.zeros(n)
g[idx] = ps
g[t] -= 1.0
print(f"稀疏版非零梯度比例={np.mean(np.abs(g) > 0):.4f}（k/n={k/n:.4f}）")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(hist_full, label="full softmax")
ax.plot(hist_sparse, label=f"sparse softmax (k={k})")
ax.axhline(np.log(2), color="k", ls=":", label=r"$\ln 2$")
ax.set_ylim(0, 2)
ax.set_xlabel("step")
ax.set_ylabel("cross entropy")
ax.set_title("Reaching the same loss")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ns = np.array([10, 30, 100, 300, 1000, 3000])
ax.loglog(ns, np.log(ns - 1), "o-", label=r"full: $\log(n-1)$")
ax.axhline(np.log(k - 1), color="tab:red", ls="--", label=r"sparse: $\log(k-1)$")
ax.set_xlabel("number of classes n")
ax.set_ylabel("required logit gap at $CE=\\ln 2$")
ax.set_title("Over-learning margin")
ax.legend()
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.bar([0, 1], [np.mean(np.abs(np.exp(s_full - logsumexp(s_full)) - (np.arange(n) == t)) > 0),
                np.mean(np.abs(g) > 0)], color=["tab:blue", "tab:red"])
ax.set_xticks([0, 1])
ax.set_xticklabels(["full", "sparse"])
ax.set_ylabel("nonzero gradient fraction")
ax.set_title("Gradient sparsity")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("fig_07_06_sparse_softmax.png", dpi=150, bbox_inches="tight")
print("saved fig_07_06_sparse_softmax.png")
