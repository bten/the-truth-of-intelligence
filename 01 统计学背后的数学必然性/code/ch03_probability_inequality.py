"""验证概率不等式 sum_{i=0}^j p^i <= sum_{i=0}^j (log(1/(1-p)))^i / i!.

参考：https://spaces.ac.cn/archives/10902
"""
import numpy as np
import matplotlib.pyplot as plt
from math import factorial

plt.rcParams["axes.unicode_minus"] = False
np.random.seed(0)


def lhs(p, j):
    return sum(p ** i for i in range(j + 1))


def rhs(p, j):
    x = np.log(1.0 / (1.0 - p))
    return sum(x ** i / factorial(i) for i in range(j + 1))


p = np.linspace(0.0, 0.99, 2000)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for j in [1, 3, 5, 10]:
    ratio = rhs(p, j) / lhs(p, j)
    axes[0].plot(p, ratio, label=f"j={j}")
    print(f"j={j:2d}: min RHS/LHS = {ratio.min():.9f} at p = {p[ratio.argmin()]:.4f}")

axes[0].axhline(1.0, color="k", ls="--", lw=1)
axes[0].set_xlabel("p")
axes[0].set_ylabel("RHS / LHS")
axes[0].set_title("Inequality ratio")
axes[0].legend()
axes[0].grid(alpha=0.3)


def compose_coeffs(j, order=8):
    """f_j(x(p)) 在 p=0 处的泰勒系数，x(p)=log(1/(1-p))。

    用截断多项式复合：x 的 p^k 系数为 1/k（k>=1）。
    """
    x = np.array([0.0] + [1.0 / k for k in range(1, order + 1)])
    acc = np.zeros(order + 1)
    acc[0] = 1.0
    power = np.array([1.0] + [0.0] * order)
    for i in range(1, j + 1):
        power = np.convolve(power, x)[: order + 1]
        acc[: len(power)] += power / factorial(i)
    return acc


coeffs = compose_coeffs(5, order=8)
print("j=5 Taylor coefficients:", np.round(coeffs, 6))
print("coeffs k<=5 all one:", np.allclose(coeffs[:6], 1.0))
print("coeffs k>5 in (0,1):", bool(np.all((coeffs[6:] > 0) & (coeffs[6:] < 1))))

axes[1].bar(np.arange(len(coeffs)), coeffs, color="steelblue", alpha=0.85)
axes[1].axhline(1.0, color="r", ls="--", lw=1)
axes[1].set_xlabel("k")
axes[1].set_ylabel("coefficient of p^k")
axes[1].set_title("Taylor coefficients (j=5)")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_01_03_prob_inequality.png", dpi=150)
print("saved fig_01_03_prob_inequality.png")
