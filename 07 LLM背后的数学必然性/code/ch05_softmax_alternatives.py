"""
Softmax 及其替代品的性质对照
参考：苏剑林《通向概率分布之路：盘点Softmax及其替代品》
      https://spaces.ac.cn/archives/10145

四个数值事实：
  1) Softmax 的雅可比矩阵满足 (1/2)||dp/dx||_1 = 1 - sum(p^2)，
     越接近 one-hot 梯度越小；
  2) Taylor Softmax 始终为正但比 Softmax 更“长尾”，熵更大；
  3) Sparsemax 自适应地产生精确的零，且随 logits 尺度增大而更稀疏；
  4) Sparse Softmax 直接截断 Top-k，恰好产生 n-k 个精确零。

运行：python ch05_softmax_alternatives.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def softmax(x):
    y = np.exp(x - x.max())
    return y / y.sum()


def taylor_softmax(x, k):
    f = np.zeros_like(x)
    term = np.ones_like(x)
    for m in range(k + 1):
        if m > 0:
            term = term * x / m
        f += term
    return f / f.sum()


def sparsemax(x):
    xs = np.sort(x)[::-1]
    x_lamb = (np.cumsum(xs) - 1) / np.arange(1, len(x) + 1)
    lamb = x_lamb[(xs >= x_lamb).argmin() - 1]
    return np.maximum(x - lamb, 0)


def sparse_softmax(x, k):
    idx = np.argsort(x)[-k:]
    p = np.zeros_like(x)
    p[idx] = np.exp(x[idx] - x[idx].max())
    return p / p.sum()


x = np.array([3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0])
names = ["Softmax", "Taylor-2", "Taylor-4", "Sparsemax", "Sparse-3"]
probs = [softmax(x), taylor_softmax(x, 2), taylor_softmax(x, 4),
         sparsemax(x), sparse_softmax(x, 3)]

print("=== 各映射的输出分布（x 从 3 递减到 -4）===")
for name, p in zip(names, probs):
    H = -np.sum(p * np.log(p + 1e-15))
    print(f"{name:>9}: sum = {p.sum():.4f}, 熵 = {H:.4f}, "
          f"最小非零概率 = {p[p > 0].min():.4f}, 精确零个数 = {int((p == 0).sum())}")

# ---------- 1. Softmax 雅可比矩阵的 L1 范数 ----------
print("\n=== Softmax 梯度：0.5*||J||_1 与 1 - ||p||^2 ===")
for scale in (0.1, 0.5, 1.0, 3.0):
    p = softmax(scale * x)
    J = np.diag(p) - np.outer(p, p)
    lhs = 0.5 * np.abs(J).sum()
    rhs = 1 - np.sum(p ** 2)
    print(f"scale = {scale:>4}: 0.5*||J||_1 = {lhs:.6f}, 1 - ||p||^2 = {rhs:.6f}")

# 有限差分核对
p = softmax(x)
J = np.diag(p) - np.outer(p, p)
eps = 1e-6
J_fd = np.zeros_like(J)
for j in range(len(x)):
    e = np.zeros_like(x)
    e[j] = eps
    J_fd[:, j] = (softmax(x + e) - softmax(x - e)) / (2 * eps)
print(f"解析雅可比与有限差分的最大偏差 = {np.abs(J - J_fd).max():.2e}")

# ---------- 2. 平移不变性 ----------
print("\n=== 平移不变性：p(x + 5) 与 p(x) 的最大偏差 ===")
for name, f in [("Softmax", softmax), ("Taylor-2", lambda z: taylor_softmax(z, 2)),
                ("Sparsemax", sparsemax)]:
    print(f"{name:>9}: {np.abs(f(x + 5) - f(x)).max():.2e}")

# ---------- 3. 稀疏度随 logits 尺度变化 ----------
scales = np.linspace(0.5, 6.0, 12)
zero_counts = []
for s in scales:
    zero_counts.append(int((sparsemax(s * x) == 0).sum()))
print("\n=== Sparsemax 的零个数随尺度变化 ===")
for s, z in zip(scales[::3], zero_counts[::3]):
    print(f"scale = {s:.1f}: 零个数 = {z}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
width = 0.16
for i, (name, p) in enumerate(zip(names, probs)):
    ax.bar(np.arange(len(x)) + (i - 2) * width, p, width, label=name)
ax.set_xlabel("class index")
ax.set_ylabel("probability")
ax.set_title("Same logits, different mappings")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ax.plot(scales, zero_counts, "o-", color="tab:blue", lw=2)
ax.set_xlabel("logit scale")
ax.set_ylabel("exact zeros")
ax.set_title("Sparsemax sparsity grows with scale")
ax.grid(alpha=0.3)

ax = axes[2]
T = np.logspace(-1, 1, 100)
for name, k in [("Softmax", None), ("Taylor-2", 2)]:
    Hs = []
    for t in T:
        z = x / t - (x / t).max()
        p = softmax(z) if k is None else taylor_softmax(z, k)
        Hs.append(-np.sum(p * np.log(p + 1e-15)))
    ax.semilogx(T, Hs, lw=2, label=name)
ax.set_xlabel("temperature T")
ax.set_ylabel("entropy")
ax.set_title("Taylor softmax keeps a heavier tail")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_05_softmax_alternatives.png", dpi=150)
print("\n图已保存：fig_07_05_softmax_alternatives.png")
