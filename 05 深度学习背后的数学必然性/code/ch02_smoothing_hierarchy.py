# -*- coding: utf-8 -*-
"""函数光滑化的层级：max -> softmax -> argmax -> soft-k-max

验证：
1. logsumexp 是 max 的光滑近似，误差随 K 指数下降；
2. softmax 是 onehot(argmax) 的光滑近似，而不是 max 的近似；
3. argmax 的光滑版是序向量与 softmax 的内积；
4. soft-k-max 用递归 softmax 选出前 k 个位置。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = np.array([2.0, 1.0, 4.0, 5.0, 3.0])
n = len(x)
idx = np.arange(1, n + 1)
argmax_true = int(np.argmax(x))
onehot = np.zeros(n)
onehot[argmax_true] = 1.0


def logsumexp(x, K):
    m = x.max()
    return m + np.log(np.sum(np.exp(K * (x - m)))) / K


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def soft_kmax(x, k, K):
    p = np.zeros_like(x)
    y = x - x.min()
    for _ in range(k):
        z = (1.0 - p) * y
        p = p + softmax(K * z)
    return p


print("真实 max =", f"{x.max():.10f}", " 真实 argmax =", argmax_true + 1)
for K in [1.0, 10.0, 100.0, 1000.0]:
    lse = logsumexp(x, K)
    p = softmax(K * x)
    l1 = np.abs(p - onehot).sum()
    arg_soft = np.sum(idx * p)
    print(f"K={K:7.1f}: logsumexp-max = {lse-x.max():.3e}, "
          f"softmax L1 = {l1:.3e}, argmax 估计 = {arg_soft:.10f}")

# soft-k-max
target_k2 = np.zeros(n)
target_k2[np.argsort(-x)[:2]] = 1.0
for K in [1.0, 10.0, 100.0]:
    pk = soft_kmax(x, 2, K)
    print(f"soft-2-max K={K:6.1f}: L1 = {np.abs(pk-target_k2).sum():.6f}, "
          f"top2 质量和 = {pk[np.argsort(-x)[:2]].sum():.8f}")

# 正确率的光滑近似：onehot 内积 -> 概率内积
target = 3  # 目标类别
p_pred = softmax(2.0 * x)
acc_hard = float(target == argmax_true)
acc_soft = p_pred[target - 1]
print("正确率硬值 =", f"{acc_hard:.1f}", " 光滑值 =", f"{acc_soft:.10f}")

# 作图
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

Ks = np.logspace(0, 3, 40)
errs = [logsumexp(x, K) - x.max() for K in Ks]
l1s = [np.abs(softmax(K * x) - onehot).sum() for K in Ks]

ax = axes[0]
ax.loglog(Ks, errs, label="logsumexp - max")
ax.loglog(Ks, l1s, label="||softmax - onehot||_1")
ax.set_xlabel("K")
ax.set_ylabel("error")
ax.set_title("two different smoothings of two different objects")
ax.legend()
ax.grid(True, which="both", alpha=0.3)

ax = axes[1]
width = 0.2
for j, K in enumerate([1.0, 10.0, 100.0]):
    ax.bar(np.arange(n) + (j - 1) * width, soft_kmax(x, 2, K),
           width=width, label=f"K={K:g}")
ax.plot(np.arange(n), target_k2, "k_", markersize=18, markeredgewidth=2,
        label="top-2 indicator")
ax.set_xticks(np.arange(n))
ax.set_xticklabels([f"x={v:g}" for v in x])
ax.set_ylabel("mass")
ax.set_title("soft-k-max: recursive top-k selection")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_02_smoothing_hierarchy.png", dpi=150, bbox_inches="tight")
print("saved fig_05_02_smoothing_hierarchy.png")
