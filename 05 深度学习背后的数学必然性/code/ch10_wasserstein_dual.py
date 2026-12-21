# -*- coding: utf-8 -*-
"""
从 Wasserstein 距离、线性规划对偶到 WGAN。
W1[p,q] = sup_{|f'|<=1} E_p[f] - E_q[f]。
一维时 W1 = int |F_p-F_q| dx，最优 f 的斜率是 -sign(F_p-F_q)。
去掉 Lipschitz 约束，线性 f=w x 的对偶值随 w 线性发散。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

x = np.linspace(-10, 10, 4001)
dx = x[1] - x[0]
normal = lambda z, m: np.exp(-0.5 * (z - m) ** 2) / np.sqrt(2 * np.pi)


def cdf(pdf):
    c = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * dx)])
    return c / c[-1]


def trapz(y):
    return np.sum(0.5 * (y[:-1] + y[1:]) * dx)


delta = 1.0
p = normal(x, 0.0)
q = normal(x, delta)
Fp, Fq = cdf(p), cdf(q)
diff = Fp - Fq
W1_cdf = trapz(np.abs(diff))

# ---------- 对偶势函数 ----------
g = -np.sign(diff)                      # 最优斜率 f' = -sign(Fp-Fq)
f = np.concatenate([[0.0], np.cumsum(0.5 * (g[:-1] + g[1:]) * dx)])
i0 = np.argmin(np.abs(x))
f = f - f[i0]                           # 以 x=0 为零点
dual_val = trapz(f * (p - q))
dual_rel = abs(dual_val - W1_cdf) / W1_cdf
slope = np.abs(np.diff(f)) / dx
lip_max = np.max(slope)

# ---------- 去掉约束：线性 f=w x ----------
mean_p = trapz(x * p)
mean_q = trapz(x * q)
gaps = {}
for w in (1.0, 4.0, 16.0):
    gaps[w] = abs(w * (mean_p - mean_q))

# ---------- W1 vs KL / JS ----------
def kl_gauss(m1, s1, m2, s2):
    return np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5


def js_gauss(m1, m2, s=1.0):
    pm, qm = normal(x, m1), normal(x, m2)
    mix = 0.5 * (pm + qm)
    return 0.5 * trapz(pm * np.log(pm / mix)) + 0.5 * trapz(qm * np.log(qm / mix))


deltas = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
W1s = deltas.copy()
KLs = deltas ** 2 / 2
JSs = np.array([js_gauss(0.0, d) for d in deltas])

# ---------- 三角不等式 ----------
W_01 = 1.0
W_12 = 1.0
W_02 = 2.0
tri_res = abs(W_01 + W_12 - W_02)

print("=== 一维 W1 与对偶 ===")
print("CDF 积分 W1 = %.12f" % W1_cdf)
print("对偶值     = %.12f" % dual_val)
print("相对误差   = %.3e" % dual_rel)
print("最优势斜率 max|Delta f|/Delta x = %.9f，Lipschitz 违反 = %.3e" %
      (lip_max, max(0.0, lip_max - 1.0)))
print()
print("=== 去掉 Lipschitz 约束 ===")
for w, gp in gaps.items():
    print("w=%5.1f  对偶间隙 = %.6f  理论 w*delta = %.6f" % (w, gp, w * delta))
print()
print("=== W1 与 KL/JS ===")
for d, w1, kl, js in zip(deltas, W1s, KLs, JSs):
    print("delta=%.1f  W1=%.6f  KL=%.6f  KL/W1=%.6f  JS=%.6f" %
          (d, w1, kl, kl / w1, js))
print("log 2 = %.6f" % np.log(2))
print()
print("=== 三角不等式 ===")
print("W1(0,1)+W1(1,2)=%.1f, W1(0,2)=%.1f, 残差=%.3e" %
      (W_01 + W_12, W_02, tri_res))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))

ax = axes[0, 0]
ax.plot(x, p, label=r"$p$ (真分布)")
ax.plot(x, q, label=r"$q$ (假分布)")
ax.fill_between(x, 0, np.abs(diff), alpha=0.3, color="C2", label=r"$|F_p-F_q|$")
ax.set_xlim(-6, 8); ax.set_xlabel("x"); ax.set_ylabel("密度 / CDF 差")
ax.set_title(r"$W_1=\int|F_p-F_q|\,dx$"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(x, f, label=r"$f^*(x)$")
ax.plot(x, g, "--", label="最优斜率 -sign(Fp-Fq)")
ax.set_xlim(-6, 8); ax.set_xlabel("x")
ax.set_title("Kantorovich 对偶势与它的斜率"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 0]
ws = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
ax.plot(ws, ws * delta, "o-", label=r"$w(\mu_p-\mu_q)=w\delta$")
ax.set_xlabel(r"线性势的斜率 $w$"); ax.set_ylabel("对偶间隙")
ax.set_title("无约束时对偶值线性发散"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.loglog(deltas, W1s, "o-", label=r"$W_1=\delta$")
ax.loglog(deltas, KLs, "s-", label=r"$KL=\delta^2/2$")
ax.loglog(deltas, JSs, "^-", label="JS")
ax.axhline(np.log(2), color="gray", ls=":", label=r"$\log 2$")
ax.set_xlabel(r"平移量 $\delta$"); ax.set_ylabel("距离")
ax.set_title("W1 线性增长，JS 饱和"); ax.legend(); ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_05_10_wasserstein_dual.png", dpi=150)
print("saved fig_05_10_wasserstein_dual.png")
