"""
Top-K 的三条光滑近似路线及其误差
参考：苏剑林《Softmax后传：寻找Top-K的光滑近似》
      https://spaces.ac.cn/archives/10373

四个数值事实：
  1) 迭代法、GradTopK、ThreTopK 都满足 sum(p) = k 且分量落在 [0, 1]；
  2) τ -> 0 时 ThreTopK 精确退化为 Multi-Hot，误差降到机器精度；
  3) 加权 Softmax 迭代不满足趋近性，k=2 时极限是 (1.5, 0.5, 0, ...)；
  4) GradTopK 的递归式在 τ 很小时出现 log0，直接按定义求和则稳定。

运行：python ch05_topk_smooth.py
"""

import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def softmax(x):
    y = np.exp(x - x.max())
    return y / y.sum()


def topk_hard(x, k):
    p = np.zeros_like(x)
    p[np.argsort(x)[-k:]] = 1.0
    return p


def iter_topk(x, k):
    p = np.zeros_like(x)
    z = x - x.min()
    for _ in range(k):
        p = p + softmax((1 - p) * z)
    return p


def weighted_iter_topk(x, k):
    """Stack Exchange 上的加权 Softmax 迭代（不满足趋近性的反例）。"""
    p = np.zeros_like(x)
    e = np.exp(x - x.max())
    for _ in range(k):
        w = 1 - p
        p = p + w * e / np.sum(w * e)
    return p


def gradtopk_recursive(x, k):
    """按原文的 log 递推式实现，k 步完成。"""
    logZ_i = x.copy()
    logZ = x.max()
    for i in range(1, k + 1):
        if i > 1:
            diff = np.clip(logZ_i - logZ, -np.inf, -1e-12)
            logZ_i = x + logZ + np.log(-np.expm1(diff))
        logZ = np.logaddexp.reduce(logZ_i) - np.log(i)
    return np.exp(logZ_i - logZ)


def gradtopk_exact(x, k):
    """按定义遍历全部 C(n,k) 个 k 子集，数值稳定但更慢。"""
    subsets = list(itertools.combinations(range(len(x)), k))
    logw = np.array([x[list(c)].sum() for c in subsets])
    logZ = np.logaddexp.reduce(logw)
    p = np.zeros_like(x)
    for c, lw in zip(subsets, logw):
        w = np.exp(lw - logZ)
        for i in c:
            p[i] += w
    return p


def thretopk_min(x, k):
    xs = np.sort(x)
    x_lamb = np.logaddexp.accumulate(xs)[-k:] - np.log(np.arange(k) + 1)
    xs_shift = np.pad(xs[-k:][1:], (0, 1), constant_values=np.inf)
    ok = (x_lamb <= xs_shift) & (x_lamb >= xs[-k:])
    lamb = x_lamb[np.argmax(ok)]
    return np.clip(np.exp(x - lamb), 0, 1)


def sigmoid(z):
    y = np.exp(-np.abs(z))
    return np.where(z >= 0, 1, y) / (1 + y)


def sigmoid_inv(p):
    return np.log(p / (1 - p))


def thretopk_sigmoid(x, k, eps=1e-10):
    low = x.min() - sigmoid_inv(k / len(x))
    high = x.max() - sigmoid_inv(k / len(x))
    while high - low > eps:
        mid = (low + high) / 2
        if sigmoid(x - mid).sum() > k:
            low = mid
        else:
            high = mid
    return sigmoid(x - (low + high) / 2)


x = rng.standard_normal(20) * 2
k = 3
target = topk_hard(x, k)
funcs = {
    "iter": iter_topk,
    "GradTopK": gradtopk_exact,
    "ThreTopK-min": thretopk_min,
    "ThreTopK-sig": thretopk_sigmoid,
    "weighted-iter(wrong)": weighted_iter_topk,
}

print(f"=== 各构造的性质（n = 20, k = {k}）===")
for name, f in funcs.items():
    p = f(x, k)
    print(f"{name:>21}: sum = {p.sum():.6f}, min = {p.min():.3e}, "
          f"max = {p.max():.4f}")

# 递推式与按定义求和的一致性（τ = 1 时 log0 尚未触发）
p_rec = gradtopk_recursive(x, k)
p_exa = gradtopk_exact(x, k)
print(f"\n递推式 vs 子集求和的最大偏差 = {np.abs(p_rec - p_exa).max():.2e}")

# ---------- τ -> 0 的趋近性 ----------
taus = np.array([1.0, 0.5, 0.2, 0.1, 0.05])
print("\n=== max|ST_k(x/τ) - T_k(x)| ===")
print(f"{'tau':>6}" + "".join(f"{n:>21}" for n in funcs))
err_curves = {n: [] for n in funcs}
for t in taus:
    row = []
    for name, f in funcs.items():
        e = np.abs(f(x / t, k) - target).max()
        err_curves[name].append(e)
        row.append(e)
    print(f"{t:>6.2f}" + "".join(f"{v:>21.3e}" for v in row))

# 错误迭代在低温下的极限：k=2
p_bad = weighted_iter_topk(x / 0.05, 2)
p_good = topk_hard(x / 0.05, 2)
print("\n=== 加权 Softmax 迭代在 k=2、τ=0.05 时的分量 ===")
print(f"最大分量 = {p_bad.max():.4f}（理论 1.5）, "
      f"次大分量 = {np.sort(p_bad)[-2]:.4f}（理论 0.5）")
print(f"同温度下 T_2 的分量：1 与 1")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
for name, errs in err_curves.items():
    ax.loglog(taus, np.maximum(errs, 1e-17), "o-", lw=2, label=name)
ax.set_xlabel("temperature tau")
ax.set_ylabel("max |ST_k - T_k|")
ax.set_title("Convergence to Multi-Hot as tau -> 0")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
labels = ["top-1", "top-2", "rest"]
bad_vals = [p_bad.max(), np.sort(p_bad)[-2], 0.0]
good_vals = [1.0, 1.0, 0.0]
idx = np.arange(3)
ax.bar(idx - 0.2, bad_vals, 0.38, label="weighted iter (wrong)", color="tab:red")
ax.bar(idx + 0.2, good_vals, 0.38, label="T_2 (target)", color="tab:blue")
ax.set_xticks(idx)
ax.set_xticklabels(labels)
ax.set_ylabel("component value")
ax.set_title("Wrong iteration keeps ~0.5 on the runner-up")
ax.legend()
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_05_topk_smooth.png", dpi=150)
print("\n图已保存：fig_07_05_topk_smooth.png")
