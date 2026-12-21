# -*- coding: utf-8 -*-
"""RSGAN：相对判别器就是成对逻辑回归。

对应小节：10.70 前沿进展：RSGAN——相对判别器为什么是成对逻辑回归

RSGAN 的判别器只看两个样本的差：
    min_T -E_{xr~p, xf~q} log sigma(T(xr)-T(xf))。
这正是 Bradley–Terry 成对比较模型，其总体最优解满足
    sigma(T(xr)-T(xf)) = p(xr)q(xf) / [p(xr)q(xf) + p(xf)q(xr)]，
即"把真假标签交换后还能不能分辨"的图灵测试。把该解代入生成器，
得到的目标是联合分布 p(xr)q(xf) 与 p(xf)q(xr) 之间的 f 散度。
与 SGAN 不同，T 加常数时两项自动抵消，判别器无法靠整体偏移刷分。

运行：python ch10_rsgan_pairwise.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(20181022)
M = 400000
delta = 2.0
xr = rng.normal(0.0, 1.0, M)
xf = rng.normal(delta, 1.0, M)
d = xr - xf

# ---------------- 1. 成对逻辑回归：T(x)=a x ----------------
def grad(a):
    return float(np.mean(-d / (1.0 + np.exp(a * d))))

lo, hi = -6.0, 2.0
for _ in range(100):
    mid = 0.5 * (lo + hi)
    if grad(mid) > 0:
        hi = mid
    else:
        lo = mid
a_hat = 0.5 * (lo + hi)
pair_loss = float(np.mean(np.logaddexp(0.0, -a_hat * d)))

# ---------------- 2. 最优解就是"交换后仍可分"的概率 ----------------
xs = np.linspace(-4, 6, 200)
Xr, Xf = np.meshgrid(xs, xs, indexing="ij")
pp = np.exp(-0.5 * Xr ** 2) * np.exp(-0.5 * (Xf - delta) ** 2)
pq = np.exp(-0.5 * Xf ** 2) * np.exp(-0.5 * (Xr - delta) ** 2)
true_prob = pp / (pp + pq)
model_prob = 1.0 / (1.0 + np.exp(-a_hat * (Xr - Xf)))
prob_err = float(np.abs(true_prob - model_prob).max())
prob_corr = float(np.corrcoef(true_prob.ravel(), model_prob.ravel())[0, 1])

# ---------------- 3. 平移不变性：RSGAN vs SGAN ----------------
shift = 5.0
loss_rs = float(np.mean(np.logaddexp(0.0, -a_hat * d)))
loss_rs_shift = float(np.mean(np.logaddexp(0.0, -((a_hat * xr + shift) - (a_hat * xf + shift)))))
T_s = -delta * xr + delta ** 2 / 2.0
Tf_s = -delta * xf + delta ** 2 / 2.0
def sgan_loss(c):
    return float(-np.mean(-np.log(1.0 + np.exp(-(T_s + c))))
                 - np.mean(-np.log(1.0 + np.exp(Tf_s + c))))
sgan_shift_change = sgan_loss(shift) - sgan_loss(0.0)

# ---------------- 4. 生成器的 f 散度 ----------------
deltas = np.array([0.0, 1.0, 2.0, 4.0])
fdiv = []
for dd in deltas:
    r = rng.normal(0.0, 1.0, M)
    f = rng.normal(dd, 1.0, M)
    fdiv.append(float(np.mean(np.logaddexp(0.0, dd * (f - r)))))
fdiv = np.array(fdiv)

print("=== 成对逻辑回归 ===")
print("拟合斜率 a=%.6f，理论 -delta=%.1f，相对偏差 %.3f%%"
      % (a_hat, -delta, 100 * abs(a_hat + delta) / delta))
print("成对损失 = %.6f" % pair_loss)
print("交换概率：最大绝对误差 %.3e，相关系数 %.9f" % (prob_err, prob_corr))
print("=== 平移不变性 ===")
print("RSGAN 加常数 %.0f 的损失变化 %.3e" % (shift, abs(loss_rs_shift - loss_rs)))
print("SGAN 加同样常数的损失变化 %.6f" % sgan_shift_change)
print("=== 生成器的 f 散度 ===")
for dd, v in zip(deltas, fdiv):
    print("delta=%.1f：D_f=%.6f" % (dd, v))

# ---------------- 5. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
grid = np.linspace(-4, 6, 400)
ax.plot(grid, np.exp(-0.5 * grid ** 2) / np.sqrt(2 * np.pi), label="$p$（真）")
ax.plot(grid, np.exp(-0.5 * (grid - delta) ** 2) / np.sqrt(2 * np.pi), label="$q$（假）")
ax2 = ax.twinx()
ax2.plot(grid, a_hat * grid, color="#c44e52", lw=1.8, label="最优 $T(x)=ax$")
ax2.set_ylabel("$T(x)$（差一个常数）")
ax.set_xlabel("$x$")
ax.set_ylabel("密度")
ax.set_title("相对判别器只依赖 $T$ 的差")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
idx = rng.choice(true_prob.size, 5000, replace=False)
ax.scatter(true_prob.ravel()[idx], model_prob.ravel()[idx], s=5, alpha=0.35)
ax.plot([0, 1], [0, 1], "k--", lw=1.0)
ax.set_xlabel("真实交换概率 $\\frac{p q'}{p q'+p' q}$")
ax.set_ylabel("模型 $\\sigma(T(x_r)-T(x_f))$")
ax.set_title("最优 RSGAN = 交换检验")
ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(deltas, fdiv, "o-")
ax.set_xlabel("分布平移 $\\delta$")
ax.set_ylabel("$D_f$（nat）")
ax.set_title("生成器目标在 $\\delta=0$ 处为零")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_rsgan_pairwise.png", dpi=150)
print("图已保存：fig_05_10_rsgan_pairwise.png")
