# -*- coding: utf-8 -*-
"""
第16.5节验证代码：解构 Scaling Law 的三重奏

验证：
1. 异幂不等式及其取等点；
2. 固定算力 C 下，N* ~ C^{3/7}、K* ~ C^{4/7}；
3. 数据量 D 与最优轮数 K*/D 的负相关；
4. 优化篇推出的 eta*、B*、F* 指数与经验 Law 的对照。
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(42)


def f_ineq(a, b, p, q, x):
    return a * x ** p + b * x ** (-q)


def f_ineq_min(a, b, p, q):
    return (p + q) * (a ** q * b ** p / (p ** p * q ** q)) ** (1.0 / (p + q))


def x_star(a, b, p, q):
    return (b * q / (a * p)) ** (1.0 / (p + q))


# ============================================================
# 1. 异幂不等式数值验证
# ============================================================
worst_gap = np.inf
worst_eq = 0.0
for _ in range(2000):
    a, b, p, q = rng.uniform(0.1, 5.0, 4)
    x = np.exp(rng.uniform(-8, 8))
    gap = f_ineq(a, b, p, q, x) - f_ineq_min(a, b, p, q)
    if gap < worst_gap:
        worst_gap = gap
    xs = x_star(a, b, p, q)
    rel = abs(f_ineq(a, b, p, q, xs) - f_ineq_min(a, b, p, q)) / f_ineq_min(a, b, p, q)
    worst_eq = max(worst_eq, rel)
print(f"[1] 最小裕量 {worst_gap:.3e}（应 >= 0），取等点最大相对误差 {worst_eq:.3e}")

# ============================================================
# 2. 固定算力：N* ~ C^{3/7}, K* ~ C^{4/7}
# ============================================================
gamma_hat_1, gamma_4 = 0.25, 1.0 / 3.0
alpha_hat_1, alpha_4 = 1.0, 1.0


def loss_given_compute(C, N):
    K = C / N
    return alpha_hat_1 * K ** (-gamma_hat_1) + alpha_4 * N ** (-gamma_4)


Cs = np.logspace(2, 10, 120)
N_opt, K_opt = [], []
for C in Cs:
    # 在对数网格上找最小值，再做局部细化
    Ns = np.logspace(-2, np.log10(C) + 2, 4000)
    vals = loss_given_compute(C, Ns)
    idx = int(np.argmin(vals))
    lo = Ns[max(idx - 1, 0)]
    hi = Ns[min(idx + 1, len(Ns) - 1)]
    Ns_fine = np.logspace(np.log10(lo), np.log10(hi), 400)
    best = Ns_fine[int(np.argmin(loss_given_compute(C, Ns_fine)))]
    N_opt.append(best)
    K_opt.append(C / best)

N_opt = np.array(N_opt)
K_opt = np.array(K_opt)
slope_N = np.polyfit(np.log(Cs), np.log(N_opt), 1)[0]
slope_K = np.polyfit(np.log(Cs), np.log(K_opt), 1)[0]
print(f"[2] 数值指数：N* ~ C^{slope_N:.4f}（理论 3/7={3/7:.4f}），"
      f"K* ~ C^{slope_K:.4f}（理论 4/7={4/7:.4f}）")

# ============================================================
# 3. 数据量与最优轮数
# ============================================================
alpha_10, gamma_10 = 1.0, 0.5


def loss_epochs(D, K):
    return alpha_hat_1 * K ** (-gamma_hat_1) + alpha_10 * (K / D) ** gamma_10


Ds = np.logspace(1, 9, 120)
epochs = []
for D in Ds:
    Ks = np.logspace(-1, np.log10(D) + 6, 5000)
    vals = loss_epochs(D, Ks)
    idx = int(np.argmin(vals))
    lo = Ks[max(idx - 1, 0)]
    hi = Ks[min(idx + 1, len(Ks) - 1)]
    Ks_fine = np.logspace(np.log10(lo), np.log10(hi), 400)
    best = Ks_fine[int(np.argmin(loss_epochs(D, Ks_fine)))]
    epochs.append(best / D)
epochs = np.array(epochs)
slope_epoch = np.polyfit(np.log(Ds), np.log(epochs), 1)[0]
theory_slope = -gamma_hat_1 / (gamma_hat_1 + gamma_10)
print(f"[3] 最优轮数 K*/D ~ D^{slope_epoch:.4f}（理论 {theory_slope:.4f}）")

# ============================================================
# 4. 优化篇指数对照
# ============================================================
theory = {
    "eta* ~ T": -1.0 / 2.0,
    "B* ~ K": 1.0 / 2.0,
    "F* ~ K": -1.0 / 4.0,
}
empirical = {
    "Step Law: B*~K": 0.571,
    "Microsoft: eta*~K": -0.32,
    "Chinchilla: F*~K": -0.28,
}
print("[4] 理论指数：", {k: round(v, 4) for k, v in theory.items()})
print("    经验指数：", empirical)

# ============================================================
# 绘图
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))

ax = axes[0, 0]
a, b, p, q = 1.3, 0.7, 1.5, 0.8
xs = np.logspace(-2, 2, 400)
ax.plot(xs, f_ineq(a, b, p, q, xs), lw=2, label="a x^p + b x^{-q}")
ax.axhline(f_ineq_min(a, b, p, q), color="tab:red", ls="--", lw=1.5,
           label="异幂不等式下界")
ax.axvline(x_star(a, b, p, q), color="tab:green", ls=":", lw=1.5,
           label="取等点 x*")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("x")
ax.set_ylabel("目标值")
ax.set_title("(A) 异幂不等式：最小值点仍在幂律上")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.loglog(Cs, N_opt, lw=2, label=f"数值 N*（斜率 {slope_N:.3f}）")
ax.loglog(Cs, K_opt, lw=2, label=f"数值 K*（斜率 {slope_K:.3f}）")
ax.loglog(Cs, N_opt[0] * (Cs / Cs[0]) ** (3 / 7), "--", color="tab:blue",
          label="理论 C^{3/7}")
ax.loglog(Cs, K_opt[0] * (Cs / Cs[0]) ** (4 / 7), "--", color="tab:orange",
          label="理论 C^{4/7}")
ax.set_xlabel("算力 C")
ax.set_ylabel("最优规模")
ax.set_title("(B) 固定算力：N* 与 K* 的指数")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, which="both")

ax = axes[1, 0]
ax.loglog(Ds, epochs, lw=2, label=f"数值 K*/D（斜率 {slope_epoch:.3f}）")
ax.loglog(Ds, epochs[0] * (Ds / Ds[0]) ** theory_slope, "--", color="tab:red",
          label=f"理论 D^{theory_slope:.3f}")
ax.set_xlabel("数据量 D")
ax.set_ylabel("最优训练轮数 K*/D")
ax.set_title("(C) 数据越少，最优轮数越多")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, which="both")

ax = axes[1, 1]
labels = ["eta* vs T", "B* vs K", "F* vs K"]
theory_vals = [-0.5, 0.5, -0.25]
emp_vals = [-0.32, 0.571, -0.28]
xpos = np.arange(len(labels))
ax.bar(xpos - 0.18, theory_vals, 0.36, label="理论（γ=1,1/2,1）")
ax.bar(xpos + 0.18, emp_vals, 0.36, label="经验 Law")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(xpos)
ax.set_xticklabels(["η*~K^c", "B*~K^c", "F*~K^c"])
ax.set_ylabel("指数 c")
ax.set_title("(D) 理论指数与经验 Law 的对照")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_16_02.png", dpi=150, bbox_inches="tight")
plt.show()
