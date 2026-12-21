# -*- coding: utf-8 -*-
"""
exp(x) 在 x=0 处的偶次泰勒展开为什么总是正的
参考：苏剑林《exp(x)在x=0处的偶次泰勒展开式总是正的》
      https://spaces.ac.cn/archives/7919

记 f_n(x) = sum_{k=0}^n x^k / k!。关键恒等式是
    f_n'(x) = f_{n-1}(x)
若 n 为偶数，则 f_n 是首项为正的偶次多项式，两端都趋于 +inf；
在任意极值点 f_n'(x)=0，即 f_{n-1}(x)=0，于是
    f_n(x) = f_{n-1}(x) + x^n/n! = x^n/n! >= 0.
所以 f_n 的最小值非负；又 x=0 不是极值点，故严格为正。

脚本验证：
  1) 偶次 f_n 的最小值等于 x*^n/n!，且严格为正；
  2) 奇次展开不成立（n=3 在负半轴趋于 -inf）；
  3) 泰勒 softmax 的合法性与非单调性；
  4) 截断到极小值点后恢复单调。
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def f(n, x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    term = np.ones_like(x)
    for k in range(n + 1):
        if k > 0:
            term = term * x / k
        out = out + term
    return out


def golden_min(func, a, b, iters=200):
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    for _ in range(iters):
        if func(c) < func(d):
            b = d
        else:
            a = c
        c = b - gr * (b - a)
        d = a + gr * (b - a)
    return 0.5 * (a + b)


print("=== 偶次泰勒展开的极小值（x* 由黄金分割搜索）===")
print("  n |    x*     |  f_n(x*)  | x*^n/n!  | 与 x*^n/n! 的差")
mins = {}
for n in [2, 4, 6, 8, 10]:
    xs = golden_min(lambda t: float(f(n, t)), -10.0, 0.0)
    fs = float(f(n, xs))
    theory = xs ** n / math.factorial(n)
    mins[n] = (xs, fs)
    print("  %2d | %8.5f | %8.6f | %8.6f | %.3e"
          % (n, xs, fs, theory, abs(fs - theory)))

# 导数恒等式：数值导数与 f_{n-1} 的最大偏差
n = 8
grid = np.linspace(-6, 4, 4001)
h = 1e-6
num_deriv = (f(n, grid + h) - f(n, grid - h)) / (2 * h)
err_deriv = np.abs(num_deriv - f(n - 1, grid)).max()

# 奇次反例
odd_val = float(f(3, -10.0))
print("\n导数恒等式 f_8'(x)=f_7(x) 的最大数值偏差：%.3e" % err_deriv)
print("奇次反例：f_3(-10) = %.3f < 0，且 x->-inf 时 f_3->-inf" % odd_val)

# ---------------- 泰勒 softmax ----------------
def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def entropy(p):
    p = np.asarray(p, dtype=float)
    return float(-(p * np.log(p + 1e-300)).sum())


logits = np.array([0.0, 5.0, 10.0])
p_soft = softmax(logits)
p_t4 = f(4, logits) / f(4, logits).sum()
print("\n=== logits = [0, 5, 10] ===")
print("softmax     :", np.round(p_soft, 6), " max=%.6f  H=%.6f" % (p_soft.max(), entropy(p_soft)))
print("taylor-4    :", np.round(p_t4, 6), " max=%.6f  H=%.6f" % (p_t4.max(), entropy(p_t4)))

# 二分类 [x, 0]：观察负半轴的非单调
xs_grid = np.linspace(-12, 8, 2001)
p_soft_2 = 1.0 / (1.0 + np.exp(-xs_grid))
p_t4_2 = f(4, xs_grid) / (f(4, xs_grid) + 1.0)

n_clip = 4
xstar = mins[n_clip][0]
fstar = mins[n_clip][1]
p_clip_2 = np.where(xs_grid > xstar, f(4, xs_grid), fstar) / (
    np.where(xs_grid > xstar, f(4, xs_grid), fstar) + 1.0)

# 单调性检查
def monotone_violations(p, x):
    d = np.diff(p)
    return int(np.sum(d < -1e-12)), float(d.min())


viol_raw = monotone_violations(p_t4_2, xs_grid)[0]
viol_clip = monotone_violations(p_clip_2, xs_grid)[0]

x_test = -10.0
p_soft_x = 1.0 / (1.0 + math.exp(10.0))
p_t4_x = float(f(4, x_test) / (f(4, x_test) + 1.0))
p_clip_x = float(fstar / (fstar + 1.0))
print("\n=== 二分类 [x, 0]，x = -10 ===")
print("softmax p1 = %.3e" % p_soft_x)
print("taylor-4 p1 = %.6f  （最小 logit 反而拿到最大概率）" % p_t4_x)
print("截断后 p1   = %.6f  （x<=x*=%.4f 时压到 f(x*)）" % (p_clip_x, xstar))
print("单调性违反点数：原始 taylor-4 %d 个，截断后 %d 个" % (viol_raw, viol_clip))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

xg = np.linspace(-5, 2, 600)
for n in [2, 4, 6, 8, 10]:
    axes[0].plot(xg, f(n, xg), lw=1.4, label="$f_%d$" % n)
    axes[0].plot([mins[n][0]], [mins[n][1]], "o", ms=4, color="k")
axes[0].axhline(0, color="gray", lw=0.8, ls=":")
axes[0].set_xlabel("x")
axes[0].set_ylabel("$f_n(x)$")
axes[0].set_title("even Taylor truncations stay positive")
axes[0].set_ylim(-0.5, 8)
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8, ncol=2)

axes[1].plot(xs_grid, p_soft_2, lw=1.6, label="softmax")
axes[1].plot(xs_grid, p_t4_2, lw=1.6, label="taylor-4")
axes[1].plot(xs_grid, p_clip_2, "--", lw=1.6, label="clipped taylor-4")
axes[1].axvline(xstar, color="gray", ls=":", lw=1)
axes[1].set_xlabel("logit x  (classes [x, 0])")
axes[1].set_ylabel("p(class 1)")
axes[1].set_title("even Taylor is not monotone on the negative side")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_06_taylor_softmax.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_06_taylor_softmax.png")
