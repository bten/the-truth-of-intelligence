# -*- coding: utf-8 -*-
"""GAN-QP：平方势散度为什么把 Lipschitz 约束"内生化"。

对应小节：10.68 前沿进展：GAN-QP——平方势散度与自适应 Lipschitz 约束

判别器目标逐点为
    max_{dT} [ dT - dT^2 / (2 lambda d(xr,xf)) ]，
一阶条件给出 dT* = lambda d；最优解满足
    dT*/(lambda d) = (p q' - p' q)/(p q' + p' q)，
其绝对值天然不超过 1——不需要 WGAN 的 1-Lipschitz 投影。
对点质量分布，散度值为 lambda d/2，随分离距离线性增长；
而 SGAN 的 JS 散度恒为 log 2，对分离距离的导数为 0。

运行：python ch10_gan_qp_divergence.py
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

rng = np.random.default_rng(20181120)

# ---------------- 1. 逐点凹二次：标量迭代 ----------------
eta = 0.02
step_hist = {}
for lam in [1.0, 2.0, 5.0]:
    z = 0.0
    hist = []
    for _ in range(6000):
        z = z + eta * (1.0 - z / lam)     # d = 1
        hist.append(z)
    step_hist[lam] = np.array(hist)

# ---------------- 2. 连续分布：线性判别器的最优斜率 ----------------
delta = 2.0
M = 400000
xr = rng.normal(0.0, 1.0, M)
xf = rng.normal(delta, 1.0, M)
diff = xr - xf
ad = np.abs(diff)
lam_list = [1.0, 2.0, 4.0]
slopes, values = [], []
for lam in lam_list:
    a = lam * np.mean(diff) / np.mean(ad)     # 线性 T 的闭式最优
    val = float(np.mean(a * diff - (a * diff) ** 2 / (2 * lam * ad)))
    slopes.append(a)
    values.append(val)
slopes = np.array(slopes)
values = np.array(values)

a1 = slopes[0]
ratio = a1 * diff / ad
th_ratio = -np.tanh(delta * diff / 2.0)
corr = float(np.corrcoef(ratio, th_ratio)[0, 1])
mae = float(np.mean(np.abs(ratio - th_ratio)))
max_ratio = float(np.abs(ratio).max())

# ---------------- 3. 点质量：JS 饱和 vs QP 线性 ----------------
seps = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
JS = np.full_like(seps, np.log(2.0))
QP = 0.5 * seps                       # lambda = 1
js_slope = (np.log(2.0) - np.log(2.0)) / 1.0
qp_slope = 0.5

print("=== 逐点二次项（d=1）===")
for lam in [1.0, 2.0, 5.0]:
    print("lambda=%.0f：6000 步后 dT=%.6f，dT/(lambda d)=%.6f" %
          (lam, step_hist[lam][-1], step_hist[lam][-1] / lam))
print("=== 连续高斯（delta=%.1f）===" % delta)
print("lambda=1：斜率 a=%.6f，散度=%.6f" % (slopes[0], values[0]))
print("比值上界 max|dT/(lambda d)|=%.6f，与 tanh 最优解的相关系数 %.6f，平均绝对差 %.6f"
      % (max_ratio, corr, mae))
print("=== lambda 只是缩放 ===")
for lam, a, v in zip(lam_list, slopes, values):
    print("lambda=%.0f：a=%.6f，散度=%.6f，散度/lambda=%.6f" % (lam, a, v, v / lam))
print("=== 点质量分布：JS 与 QP ===")
for s, j, q in zip(seps, JS, QP):
    print("d=%.1f：JS=%.6f，QP=%.6f" % (s, j, q))
print("对分离距离的斜率：JS=%.1f，QP=%.1f" % (js_slope, qp_slope))

# ---------------- 4. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
zs = np.linspace(0, 5.5, 300)
for lam in [1.0, 2.0, 5.0]:
    ax.plot(zs / lam, (zs - zs ** 2 / (2 * lam)), lw=1.4, label="$\\lambda=%.0f$" % lam)
ax.set_xlabel("$\\Delta T/(\\lambda d)$")
ax.set_ylabel("目标（未归一化）")
ax.set_title("凹二次：最优在 $\\Delta T=\\lambda d$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
idx = rng.choice(M, 4000, replace=False)
ax.scatter(th_ratio[idx], ratio[idx], s=6, alpha=0.35)
lim = [-1.05, 1.05]
ax.plot(lim, lim, "k--", lw=1.0)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("理论最优 $(pq'-p'q)/(pq'+p'q)$")
ax.set_ylabel("线性 $T$ 的 $\\Delta T/(\\lambda d)$")
ax.set_title("最优比值自动落在 $[-1,1]$")
ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(seps, JS, "o-", label="SGAN（JS）")
ax.plot(seps, QP, "s-", label="GAN-QP（$\\lambda=1$）")
ax.set_xlabel("两个点质量的距离 $d$")
ax.set_ylabel("散度值")
ax.set_title("JS 饱和，QP 随距离线性增长")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_gan_qp_divergence.png", dpi=150)
print("图已保存：fig_05_10_gan_qp_divergence.png")
