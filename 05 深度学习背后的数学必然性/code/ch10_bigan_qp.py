# -*- coding: utf-8 -*-
"""BiGAN-QP：双向对抗中的二次惩罚，以及重构项为什么是互信息的下界。

对应小节：10.67 前沿进展：BiGAN-QP——二次惩罚为什么同时是梯度与约束

判别器对 ΔT 的目标是逐点的凹二次函数
    max_{ΔT} [ ΔT - ΔT^2 / (2 λ d) ]，
一阶条件直接给出 ΔT* = λ d，梯度 1 - ΔT/(λ d) 在 ΔT* 处恰好为零：
二次项既是梯度（不消失）又是约束（不爆炸），替代了 WGAN 的 Lipschitz 约束。
生成侧的重构项 ||z - E(G(z))||^2 是条件熵的上界（高斯最大熵），
所以最小化它就是最大化互信息 I(z; G(z)) 的下界。

运行：python ch10_bigan_qp.py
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

rng = np.random.default_rng(20181210)

# ---------------- 1. 二次惩罚的逐点最优与梯度 ----------------
d = 1.0
lam_list = [1.0, 2.0, 5.0]
D = np.linspace(0.0, 6.0, 600)
lam0 = 2.0
obj0 = D - D ** 2 / (2 * lam0 * d)
grad0 = 1 - D / (lam0 * d)

eta = 0.01
traj = {}
for lam in lam_list:
    dd = 0.0
    hist = []
    for _ in range(4000):
        dd = dd + eta * (1 - dd / (lam * d))
        hist.append(dd)
    traj[lam] = np.array(hist)

linear = np.arange(1, 2001) * eta          # 无二次项：线性目标，梯度恒为 1

# ---------------- 2. 反对称化：常数偏移自动抵消 ----------------
T1, T2 = 0.73, -0.41
c = 12.5
anti_shift_err = abs((T1 + c) - (T2 + c) - (T1 - T2))
grad_at = {r: 1 - r for r in [0.0, 0.5, 0.99, 1.0, 1.5]}

# ---------------- 3. 重构误差上界条件熵、下界互信息 ----------------
N = 300000
c_true = (rng.random(N) < 0.5).astype(float)
z = c_true * 2 - 1 + 0.5 * rng.normal(size=N)
sigmas = [0.15, 0.25, 0.4, 0.6, 0.8, 1.0]
bins = 120
rng_lim = 5.0
edges = np.linspace(-rng_lim, rng_lim, bins + 1)
dz = edges[1] - edges[0]

hz_bin, _ = np.histogram(z, bins=edges)
hz_bin = hz_bin[hz_bin > 0] / hz_bin.sum()
h_z = -np.sum(hz_bin * np.log(hz_bin)) + np.log(dz)   # 微分熵估计

h_cond, mse, bound, mi = [], [], [], []
for s in sigmas:
    zh = z + s * rng.normal(size=N)
    H2, _, _ = np.histogram2d(z, zh, bins=[edges, edges])
    H1, _ = np.histogram(zh, bins=edges)
    p2 = H2[H2 > 0] / N
    p1 = H1[H1 > 0] / N
    hc = -np.sum(p2 * np.log(p2)) + np.sum(p1 * np.log(p1)) + np.log(dz)
    m = float(np.mean((z - zh) ** 2))
    h_cond.append(hc)
    mse.append(m)
    bound.append(0.5 * np.log(2 * np.pi * np.e * m))
    mi.append(h_z - hc)

print("=== 二次惩罚 ===")
print("lam d = %.1f 时一阶条件 ΔT*=%.6f，目标值 %.6f" % (lam0 * d, lam0 * d, lam0 * d / 2))
for lam in lam_list:
    print("lam=%.1f：4000 步后 ΔT=%.6f，理论 λd=%.6f，一阶梯度 %.3e"
          % (lam, traj[lam][-1], lam * d, 1 - traj[lam][-1] / (lam * d)))
print("无二次项（线性目标）2000 步后 ΔT=%.6f，严格线性增长 %.6f"
      % (linear[-1], eta * 2000))
print("=== 反对称化 ===")
print("常数偏移 c=%.1f 引起的 ΔT 变化 %.3e" % (c, anti_shift_err))
print("梯度 1-ΔT/(λd)：" + "，".join("ΔT=%.2f→%.4f" % (k, v) for k, v in grad_at.items()))
print("=== 重构项与互信息（h(z)=%.6f nat）===" % h_z)
for s, hc, m, b, i in zip(sigmas, h_cond, mse, bound, mi):
    print("sigma=%.2f：MSE=%.6f，条件熵 %.6f，上界 %.6f，gap %.6f，互信息 %.6f"
          % (s, m, hc, b, b - hc, i))

# ---------------- 4. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.plot(D / (lam0 * d), obj0 / (lam0 * d), lw=1.6, label="目标（归一化）")
ax.plot(D / (lam0 * d), grad0, lw=1.6, label="梯度 $1-\\Delta T/(\\lambda d)$")
ax.axvline(1.0, ls=":", color="gray")
ax.axhline(0, color="black", lw=0.5)
ax.set_xlabel("$\\Delta T/(\\lambda d)$")
ax.set_title("二次惩罚：最优在 $\\Delta T=\\lambda d$，梯度恰为零")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
for lam in lam_list:
    ax.plot(traj[lam], lw=1.4, label="$\\lambda d=%.0f$" % (lam * d))
ax.plot(linear, lw=1.2, ls="--", label="无二次项（WGAN 型）")
ax.set_xlabel("步数")
ax.set_ylabel("$\\Delta T$")
ax.set_title("二次项把判别器的差值钉在 $\\lambda d$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(sigmas, h_cond, "o-", label="实测 $h(z|\\hat z)$")
ax.plot(sigmas, bound, "s--", label="高斯上界 $\\log\\sqrt{2\\pi e\\,\\mathrm{MSE}}$")
ax.set_xlabel("重构噪声 $\\sigma$")
ax.set_ylabel("条件熵（nat）")
ax2 = ax.twinx()
ax2.plot(sigmas, mi, "^-", color="#55a868", label="互信息 $I(z;\\hat z)$")
ax2.set_ylabel("互信息（nat）")
ax.set_title("重构误差越小，互信息下界越高")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower right")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_bigan_qp.png", dpi=150)
print("图已保存：fig_05_10_bigan_qp.png")
