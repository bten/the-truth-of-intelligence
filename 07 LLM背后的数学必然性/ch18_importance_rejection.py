"""受限文本生成中的重要性采样与拒绝采样：为什么高维下拒绝采样必然失效。

目标 p(x) = prod_i p_i(x_i)（长度 L、词表 V），提议 q 为均匀分布。
拒绝采样需要 M = max_x p(x)/q(x) = prod_i (V * max p_i)，
接受率 = 1/M，随 L 指数衰减。
自归一化重要性采样的有效样本量满足 ESS/N = 1 / E_q[(rho/q)^2]。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
V = 8
Lmax = 8
logits = np.array([2.0, 1.0, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5])
p1 = np.exp(logits - logits.max())
p1 /= p1.sum()
pmax = p1.max()
print(f"单词表 V={V}, 单步最大概率={pmax:.6f}, 失配因子 V*pmax={V*pmax:.4f}")


def exact_acceptance(L):
    return (1.0 / (V * pmax)) ** L


def exact_ess(L):
    # E_q[w^2] = prod_i V^2 * sum_v p_i(v)^2
    second = (V ** 2) * np.sum(p1 ** 2)
    return 1.0 / (second ** L)


Ls = np.arange(1, Lmax + 1)
acc = np.array([exact_acceptance(L) for L in Ls])
ess = np.array([exact_ess(L) for L in Ls])
for L in [1, 2, 4, 8]:
    print(f"L={L}: 拒绝采样接受率={exact_acceptance(L):.3e}, ESS/N={exact_ess(L):.3e}")

# ---------- 小 L 上的经验核验 ----------
for L in [1, 2, 3]:
    n_prop = 2_000_000
    x = rng.integers(0, V, size=(n_prop, L))
    logp = np.log(p1)[x].sum(axis=1)
    logq = -L * np.log(V)
    logM = np.log(pmax) * L - logq
    accept_prob = np.exp(logp - logq - logM)
    keep = rng.random(n_prop) < accept_prob
    print(f"L={L}: 经验接受率={keep.mean():.6e}（精确 {exact_acceptance(L):.6e}），"
          f"接受样本数={keep.sum()}")

# ---------- 目标分布与关键词约束示例 ----------
# rho(x,c) = p(x) * chi(x,c)，chi 要求第一个词等于下标 0
p_first0 = p1[0]
print(f"约束“首词必须为 0”使目标质量占比={p_first0:.6f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.semilogy(Ls, acc, "o-", label="rejection acceptance $1/M$")
ax.set_xlabel("sequence length L")
ax.set_ylabel("acceptance rate")
ax.set_title("Rejection sampling collapses exponentially")
ax.grid(alpha=0.3, which="both")
ax.legend()

ax = axes[1]
ax.plot(Ls, ess, "s-", color="tab:red")
ax.set_xlabel("sequence length L")
ax.set_ylabel("ESS / N")
ax.set_title("Importance sampling: weight degeneracy")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig_07_18_importance_rejection.png", dpi=150, bbox_inches="tight")
print("saved fig_07_18_importance_rejection.png")
