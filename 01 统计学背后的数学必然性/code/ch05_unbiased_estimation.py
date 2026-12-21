# -*- coding: utf-8 -*-
"""贝塞尔校正：为什么样本方差要除以 n-1

验证三件事：
1. 有偏方差 E[1/n * sum (xi-xbar)^2] = (n-1)/n * sigma^2；
2. 无偏方差 E[1/(n-1) * sum (xi-xbar)^2] = sigma^2；
3. 无偏方差等于所有样本对距离平方的平均：sum_i (xi-xbar)^2 = (1/n) sum_{i<j}(xi-xj)^2。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20241201)

MU = 3.0
SIGMA = 2.0
REPEAT = 200000

# ---------- 1. 重复抽样，核对偏差因子 ----------
ns = [1, 2, 3, 5, 10, 20, 50]
ratios_biased = []
ratios_unbiased = []
for n in ns:
    data = rng.normal(MU, SIGMA, size=(REPEAT, n))
    xbar = data.mean(axis=1, keepdims=True)
    ss = ((data - xbar) ** 2).sum(axis=1)
    biased = ss / n
    ratios_biased.append(biased.mean() / SIGMA ** 2)
    if n > 1:
        ratios_unbiased.append((ss / (n - 1)).mean() / SIGMA ** 2)
    else:
        ratios_unbiased.append(np.nan)

# 单样本的极端情形：每个“样本”只有一个值，有偏估计恒为 0
one_sample = rng.normal(MU, SIGMA, size=REPEAT)
biased_one = ((one_sample - one_sample) ** 2) / 1.0
print("n=1 有偏方差的均值 =", f"{biased_one.mean():.10f}")

# ---------- 2. 两两距离恒等式 ----------
n_id = 8
x = rng.normal(MU, SIGMA, size=n_id)
s2 = ((x - x.mean()) ** 2).sum() / (n_id - 1)
pair_sum = 0.0
for i in range(n_id):
    for j in range(i + 1, n_id):
        pair_sum += (x[i] - x[j]) ** 2
s2_pair = pair_sum / (n_id * (n_id - 1))
identity_err = abs(s2 - s2_pair)
print("两两距离恒等式的最大误差 =", f"{identity_err:.3e}")
print("n=8 时 s^2 =", f"{s2:.10f}", " 两两距离平均 =", f"{s2_pair:.10f}")

# ---------- 3. 打印关键数值 ----------
for n, rb, ru in zip(ns, ratios_biased, ratios_unbiased):
    if n == 1:
        print(f"n={n:2d}: E[有偏]/sigma^2 = {rb:.8f}, 理论 = {(n-1)/n:.8f}")
    else:
        print(f"n={n:2d}: E[有偏]/sigma^2 = {rb:.8f}, 理论 = {(n-1)/n:.8f}; "
              f"E[无偏]/sigma^2 = {ru:.8f}")

# n=5 的估计量分布，用于画图
n_plot = 5
data = rng.normal(MU, SIGMA, size=(REPEAT, n_plot))
xbar = data.mean(axis=1, keepdims=True)
ss = ((data - xbar) ** 2).sum(axis=1)
biased = ss / n_plot
unbiased = ss / (n_plot - 1)
print("n=5 有偏均值/真值 =", f"{biased.mean()/SIGMA**2:.8f}")
print("n=5 无偏均值/真值 =", f"{unbiased.mean()/SIGMA**2:.8f}")

# ---------- 4. 作图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

ax = axes[0]
ax.plot(ns, ratios_biased, "o-", label="biased  E[s2_biased]/sigma^2")
ax.plot([n for n in ns if n > 1],
        [r for n, r in zip(ns, ratios_unbiased) if n > 1],
        "s-", label="unbiased  E[s2_unbiased]/sigma^2")
ax.axhline(1.0, color="k", ls="--", lw=1)
ax.set_xscale("log")
ax.set_xlabel("sample size n")
ax.set_ylabel("ratio to true variance")
ax.set_title("Bessel correction: (n-1)/n vs 1")
ax.set_ylim(0, 1.08)
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
bins = np.linspace(0, 12, 60)
ax.hist(biased, bins=bins, density=True, alpha=0.45, label="biased / n")
ax.hist(unbiased, bins=bins, density=True, alpha=0.45, label="unbiased / (n-1)")
ax.axvline(SIGMA ** 2, color="k", ls="--", lw=1.5, label="true variance")
ax.set_xlabel("estimated variance")
ax.set_ylabel("density")
ax.set_title("n=5: biased mass sits left of the truth")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("fig_01_05_unbiased_estimation.png", dpi=150, bbox_inches="tight")
print("saved fig_01_05_unbiased_estimation.png")
