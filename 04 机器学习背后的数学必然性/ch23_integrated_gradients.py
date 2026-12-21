"""积分梯度：把"重要性"定义为沿路径的梯度积分。

对输入 x、基线 x'，积分梯度定义为

    IG_i(x) = (x_i - x'_i) * ∫_0^1 ∂F(x' + α(x-x')) / ∂x_i dα.

它是唯一同时满足完备性、敏感性、实现不变性与线性性的路径归因。本脚本核对：
1) 完备性 Σ_i IG_i = F(x)-F(x') 是精确恒等式，而朴素梯度 Σ_i g_i (x_i-x'_i)
   在饱和区严重低估；
2) 黎曼和误差随 n 按 1/n 下降（左端点规则）；
3) 对线性模型 IG 就是 w_i (x_i-x'_i)，且代数等价的两条实现给出相同归因；
4) 路径可以弯曲，完备性仍成立，但归因会随路径改变——路径本身就是建模选择。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 1D 饱和函数 ----------
def F1(x):
    return 1.0 / (1.0 + np.exp(-4.0 * (x - 1.0)))


def g1(x):
    s = F1(x)
    return 4.0 * s * (1.0 - s)


x0, xb = 3.0, 0.0
naive = g1(x0) * (x0 - xb)
ig_true = F1(x0) - F1(xb)


def ig_1d(n, rule="left"):
    if rule == "left":
        alphas = np.linspace(0.0, 1.0, n, endpoint=False)
    elif rule == "mid":
        alphas = (np.arange(n) + 0.5) / n
    else:
        alphas = np.linspace(0.0, 1.0, n)
    pts = xb + alphas * (x0 - xb)
    return float((x0 - xb) * np.mean(g1(pts)))


print(f"F(3)-F(0) = {ig_true:.12f}")
print(f"naive gradient attribution = {naive:.12f}  completeness gap = {ig_true-naive:.12f}")
for n in [10, 100, 1000, 10000]:
    print(f"IG left rule n={n:5d}: {ig_1d(n):.12f}  error={abs(ig_1d(n)-ig_true):.3e}")
for n in [10, 100, 1000]:
    print(f"IG midpoint n={n:5d}: {ig_1d(n,'mid'):.12f}  error={abs(ig_1d(n,'mid')-ig_true):.3e}")

# ---------- 2D 线性：IG = w * (x-x') ----------
w = np.array([2.0, -1.0])
x2 = np.array([1.2, -0.7])
xb2 = np.zeros(2)


def F_lin(x):
    return float(w @ x)


def grad_lin(x):
    return w


def ig_path(func_grad, x, xb, n=2000, curve=None, curve_deriv=None):
    alphas = (np.arange(n) + 0.5) / n
    acc = np.zeros_like(x)
    for a in alphas:
        p = xb + a * (x - xb)
        dgam = x - xb
        if curve is not None:
            p = p + curve(a)
            dgam = dgam + curve_deriv(a)
        acc += func_grad(p) * dgam
    return acc / n


ig_lin = ig_path(grad_lin, x2, xb2)
print("linear IG:", np.round(ig_lin, 12).tolist(),
      " expected:", (w * x2).tolist(),
      f" max|err|={np.max(np.abs(ig_lin - w * x2)):.3e}")

# ---------- 实现不变性：两条代数等价的实现 ----------
def F_a(x):
    return (x[0] + x[1]) ** 2


def F_b(x):
    return x[0] ** 2 + 2.0 * x[0] * x[1] + x[1] ** 2


def grad_fd(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


ig_a = ig_path(lambda p: grad_fd(F_a, p), x2, xb2)
ig_b = ig_path(lambda p: grad_fd(F_b, p), x2, xb2)
print("implementation invariance: max|IG_a - IG_b| =", f"{np.max(np.abs(ig_a-ig_b)):.3e}")

# 线性网络 W2@W1 与合并矩阵
W1 = np.array([[1.5, 0.2], [-0.3, 0.8]])
W2 = np.array([[0.7, -0.4], [0.1, 1.2]])
Wc = W2 @ W1


def F_net(x):
    return float((W2 @ (W1 @ x))[0])


def F_col(x):
    return float((Wc @ x)[0])


ig_net = ig_path(lambda p: grad_fd(F_net, p), x2, xb2)
ig_collapsed = ig_path(lambda p: grad_fd(F_col, p), x2, xb2)
print("network vs collapsed max|diff| =", f"{np.max(np.abs(ig_net-ig_collapsed)):.3e}")

# ---------- 2D 非线性：路径依赖但完备性不变 ----------
def F_nl(x):
    return x[0] ** 2 * x[1] + 1.0 / (1.0 + np.exp(-2.0 * x[0] * x[1]))


def grad_nl(p):
    return grad_fd(F_nl, p)


xn = np.array([1.5, 0.8])
xbn = np.zeros(2)
ig_straight = ig_path(grad_nl, xn, xbn, n=4000)
# 弯曲路径：加一条端点为 0 的正弦拱
tangent = np.array([-xn[1], xn[0]]) / np.linalg.norm(xn)


def curve(a):
    return 0.6 * np.sin(np.pi * a) * tangent


def curve_deriv(a):
    return 0.6 * np.pi * np.cos(np.pi * a) * tangent


ig_curved = ig_path(grad_nl, xn, xbn, n=4000, curve=curve, curve_deriv=curve_deriv)
total = F_nl(xn) - F_nl(xbn)
print("nonlinear straight IG:", np.round(ig_straight, 6).tolist(),
      " completeness:", f"{ig_straight.sum()-total:.3e}")
print("nonlinear curved IG  :", np.round(ig_curved, 6).tolist(),
      " completeness:", f"{ig_curved.sum()-total:.3e}")
print("path difference L1 =", f"{np.abs(ig_straight-ig_curved).sum():.6f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
xs = np.linspace(0, 3, 300)
ax.plot(xs, F1(xs), color="#2b6cb0", label="$F(x)=\\sigma(4(x-1))$")
ax2 = ax.twinx()
ax2.plot(xs, g1(xs), color="#c05621", ls="--", label="$F'(x)$")
ax.axvline(x0, color="k", ls=":", lw=1)
ax.set_xlabel("x")
ax.set_ylabel("F", color="#2b6cb0")
ax2.set_ylabel("gradient", color="#c05621")
ax.set_title("Saturation: gradient nearly zero, function not")
ax.grid(alpha=0.3)

ax = axes[1]
ns = np.array([5, 10, 20, 50, 100, 200, 500, 1000])
errs = np.array([abs(ig_1d(int(n)) - ig_true) for n in ns])
ax.loglog(ns, errs, "o-", label="left Riemann")
ax.loglog(ns, errs[0] * (ns[0] / ns), "k--", label=r"$C/n$")
ax.set_xlabel("n")
ax.set_ylabel("completeness error")
ax.set_title("Riemann approximation is first order")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
labels = ["$IG_1$", "$IG_2$"]
ax.bar(np.arange(2) - 0.18, ig_straight, 0.36, label="straight path", color="#2f855a")
ax.bar(np.arange(2) + 0.18, ig_curved, 0.36, label="curved path", color="#805ad5")
ax.set_xticks(range(2))
ax.set_xticklabels(labels)
ax.set_title("Both paths are complete, attributions differ")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("fig_04_23_integrated_gradients.png", dpi=150, bbox_inches="tight")
print("saved fig_04_23_integrated_gradients.png")
