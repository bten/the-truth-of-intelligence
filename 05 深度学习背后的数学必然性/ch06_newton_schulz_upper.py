"""
msign 算子的 Newton-Schulz 迭代（上）：用 Adam 寻找逐步多项式系数
参考：苏剑林《msign算子的Newton–Schulz迭代（上）》
      https://spaces.ac.cn/archives/10922

矩阵迭代 X_{t+1}=a_t X_t + b_t X_t(X_t^T X_t) + c_t X_t(X_t^T X_t)^2
在奇异值上退化为标量迭代 s_{t+1}=a_t s + b_t s^3 + c_t s^5。
本脚本用 Adam 直接优化 6 组 (a_t,b_t,c_t)，使 [0,1] 上的最大误差最小，
并与固定系数（KellerJordan）比较；最后验证四次范数初值的作用。
运行：python ch06_newton_schulz_upper.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)
KJ = (3.4445, -4.7750, 2.0315)
T = 6


def fixed_iter(x, coefs):
    y = x.copy()
    for a, b, c in coefs:
        y = a * y + b * y**3 + c * y**5
    return y


def loss_grad(w, x, k=50):
    """w: (T,3)。返回 top-k 平均误差及其解析梯度。"""
    xs = [x]
    for a, b, c in w:
        xs.append(a * xs[-1] + b * xs[-1]**3 + c * xs[-1]**5)
    err = np.abs(xs[-1] - 1)
    idx = np.argsort(err)[-k:]
    loss = err[idx].mean()
    g = np.zeros_like(x)
    g[idx] = np.sign(xs[-1][idx] - 1) / k
    gw = np.zeros_like(w)
    for t in range(T - 1, -1, -1):
        u = xs[t]
        gw[t, 0] = np.sum(g * u)
        gw[t, 1] = np.sum(g * u**3)
        gw[t, 2] = np.sum(g * u**5)
        g = g * (w[t, 0] + 3 * w[t, 1] * u**2 + 5 * w[t, 2] * u**4)
    return loss, gw

x = np.linspace(0, 1, 2001)[1:]
w = np.tile(np.array([3.5, -6.0444444444, 2.8444444444]), (T, 1))
m, v = np.zeros_like(w), np.zeros_like(w)
lr, loss0 = 2e-3, None
for it in range(1, 4001):
    loss, gw = loss_grad(w, x)
    if loss0 is None:
        loss0 = loss
    m = 0.9 * m + 0.1 * gw
    v = 0.999 * v + 0.001 * gw**2
    w = w - lr * (m / (1 - 0.9**it)) / (np.sqrt(v / (1 - 0.999**it)) + 1e-12)
    if it == 2000:
        lr *= 0.1
grid = np.logspace(-4, 0, 4000)
mask = grid >= 1e-3
err_fixed5 = np.abs(fixed_iter(grid, [KJ] * 5) - 1)
err_fixed6 = np.abs(fixed_iter(grid, [KJ] * 6) - 1)
err_opt6 = np.abs(fixed_iter(grid, list(w)) - 1)

print("Adam 优化：初始 top-50 误差 %.4f → 最终 %.2e" % (loss0, loss))
print("固定系数 5 步 max|f-1| = %.3e；6 步 = %.3e" % (err_fixed5[mask].max(), err_fixed6[mask].max()))
print("逐步系数 6 步 max|f-1| = %.3e（[1e-3,1]）" % err_opt6[mask].max())
print("逐步系数第 1 步: a=%.4f b=%.4f c=%.4f" % tuple(w[0]))

# ---------- 初值归一化：F 范数 vs 四次范数 ----------
def msign_ns(X, coefs, init="fro"):
    Y = X / np.linalg.norm(X)
    if init == "quartic":
        Y2 = Y @ Y.T
        Y4 = Y2 @ Y2
        Y = Y / (np.linalg.norm(Y4) ** 0.125)
    for a, b, c in coefs:
        Y2 = Y @ Y.T
        Y = a * Y + (b * Y2 + c * Y2 @ Y2) @ Y
    return Y


res = {"fro": [], "quartic": []}
for _ in range(6):
    A = rng.standard_normal((100, 100))
    for mode in res:
        s = np.linalg.svd(msign_ns(A, [KJ] * 5, init=mode), compute_uv=False)
        res[mode].append((s.min(), s.mean()))
min_fro = np.mean([r[0] for r in res["fro"]])
min_qua = np.mean([r[0] for r in res["quartic"]])
mean_fro = np.mean([r[1] for r in res["fro"]])
mean_qua = np.mean([r[1] for r in res["quartic"]])
print("最小奇异值 %.4f → %.4f（提升 %.2f 倍）；平均 %.4f → %.4f"
      % (min_fro, min_qua, min_qua / min_fro, mean_fro, mean_qua))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.semilogx(grid[mask], err_fixed5[mask], label="fixed coeffs, 5 steps")
ax.semilogx(grid[mask], err_fixed6[mask], label="fixed coeffs, 6 steps")
ax.semilogx(grid[mask], err_opt6[mask], label="Adam per-step coeffs, 6 steps")
ax.set_ylim(1e-6, 1.2)
ax.set_xlabel("x (input singular value)")
ax.set_ylabel("|f(x)-1|")
ax.set_title("Per-step coefficients found by Adam")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
ax = axes[1]
xpos = np.arange(2)
ax.bar(xpos - 0.18, [min_fro, mean_fro], width=0.36, label="F-norm init")
ax.bar(xpos + 0.18, [min_qua, mean_qua], width=0.36, label="quartic-norm init")
ax.set_xticks(xpos)
ax.set_xticklabels(["min singular", "mean singular"])
ax.set_title("Better normalization lifts small singular values")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("fig_05_06_newton_schulz_upper.png", dpi=150)
print("图已保存：fig_05_06_newton_schulz_upper.png")
