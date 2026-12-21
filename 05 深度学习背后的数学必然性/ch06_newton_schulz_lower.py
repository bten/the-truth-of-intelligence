"""
msign 算子的 Newton-Schulz 迭代（下）：等值振荡与贪心最优多项式
参考：苏剑林《msign算子的Newton–Schulz迭代（下）》
      https://spaces.ac.cn/archives/10996

问题：min_f max_{x∈[l,u]} |f(x)-1|，f 为奇多项式（这里取 5 阶）。
结论：逐步贪心解即全局最优；每步用等值振荡定出 a,b,c。
运行：python ch06_newton_schulz_lower.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def optimal_quintic(l, u):
    """在 [l,u] 上求 5 阶奇多项式的最优等值振荡解（Remez 简化版）。"""
    if 1 - 5e-6 <= l / u:
        return 15 / 8 / u, -10 / 8 / u**3, 3 / 8 / u**5
    q, r = (3 * l + u) / 4, (l + 3 * u) / 4
    E, old_E = np.inf, None
    while old_E is None or abs(old_E - E) > 1e-15:
        old_E = E
        LHS = np.array([[l, l**3, l**5, 1.0],
                        [q, q**3, q**5, -1.0],
                        [r, r**3, r**5, 1.0],
                        [u, u**3, u**5, -1.0]])
        a, b, c, E = np.linalg.solve(LHS, np.ones(4))
        disc = 9 * b**2 - 20 * a * c
        q, r = np.sqrt((-3 * b + np.array([-1.0, 1.0]) * np.sqrt(disc)) / (10 * c))
    return float(a), float(b), float(c)


def composition(l, num_iters, cushion=0.02407327424182761):
    """贪心复合：每一步在 [max(l, λu), u] 上求最优，再 Recenter 回 [l,u]。"""
    u = 1.0
    coefs = []
    for _ in range(num_iters):
        a, b, c = optimal_quintic(max(l, cushion * u), u)
        pl = a * l + b * l**3 + c * l**5
        pu = a * u + b * u**3 + c * u**5
        scale = 2 / (pl + pu)
        a, b, c = a * scale, b * scale, c * scale
        coefs.append((a, b, c))
        l = a * l + b * l**3 + c * l**5
        u = 2 - l
    return coefs


def apply_coefs(x, coefs):
    y = x.copy()
    for a, b, c in coefs:
        y = a * y + b * y**3 + c * y**5
    return y


coefs = composition(1e-3, 7)
a1, b1, c1 = coefs[0]

# 等值振荡校验用未 Recenter 的单步最优解（区间 [λu, u]）
l_eq, u_eq = 0.02407327424182761, 1.0
a_eq, b_eq, c_eq = optimal_quintic(l_eq, u_eq)
q, r = np.sqrt((-3 * b_eq + np.array([-1.0, 1.0]) *
                np.sqrt(9 * b_eq**2 - 20 * a_eq * c_eq)) / (10 * c_eq))
errors = np.array([a_eq * x + b_eq * x**3 + c_eq * x**5 - 1
                   for x in [l_eq, q, r, u_eq]])
E = np.abs(errors).max()

grid = np.logspace(-4, 0, 5000)
grid = grid[grid >= 1e-3]
err_opt = [np.abs(apply_coefs(grid, coefs[:t]) - 1).max() for t in range(1, 8)]

# KellerJordan 固定系数（5 步）以及同样 7 步的对照
kj = [(3.4445, -4.7750, 2.0315)] * 5
err_kj = np.abs(apply_coefs(grid, kj) - 1).max()
coefs7 = [(3.4445, -4.7750, 2.0315)] * 7
err_kj7 = np.abs(apply_coefs(grid, coefs7) - 1).max()

print("第 1 步系数（未除 1.01）: a=%.6f  b=%.6f  c=%.6f" % (a1, b1, c1))
print("等值振荡最大偏差 E = %.6f，四点误差 = %s" % (E, np.round(errors, 6)))
print("7 步贪心最优在 [1e-3,1] 的最大误差: %.3e" % err_opt[-1])
print("5 步 KellerJordan 最大误差: %.3e；7 步固定系数: %.3e" % (err_kj, err_kj7))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
xs = np.linspace(l_eq, u_eq, 400)
ax.plot(xs, np.full_like(xs, 1 + E), "--", color="gray", label="1 ± E")
ax.plot(xs, np.full_like(xs, 1 - E), "--", color="gray")
ax.plot(xs, a_eq * xs + b_eq * xs**3 + c_eq * xs**5, label="optimal quintic")
for xk in [q, r, l_eq, u_eq]:
    ax.axvline(xk, color="C1", ls=":", alpha=0.5)
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.set_title("Equioscillation of the first quintic step")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.semilogy(range(1, 8), err_opt, "o-", label="greedy optimal")
ax.semilogy(range(1, 8), [np.abs(apply_coefs(grid, [(3.4445, -4.7750, 2.0315)] * t) - 1).max()
                          for t in range(1, 8)], "s--", label="fixed KellerJordan")
ax.set_xlabel("iteration steps")
ax.set_ylabel("max |f(x)-1| on [1e-3, 1]")
ax.set_title("Greedy optimal composition converges faster")
ax.legend()
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("fig_05_06_newton_schulz_lower.png", dpi=150)
print("图已保存：fig_05_06_newton_schulz_lower.png")
