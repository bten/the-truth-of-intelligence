# -*- coding: utf-8 -*-
"""
能量视角 GAN（二）：GAN = “分析” + “采样”。
能量模型 q_theta=e^{-U}/Z 容易做理论分析、难采样；
生成模型 q_phi（z->G(z)）容易采样、难做理论分析。
用 KL(q_phi||q_theta) 把两者接起来：
  KL = -H(q_phi) + E_{q_phi}[U_theta] + log Z_theta，
于是 theta 走正负相梯度，phi 最大化熵同时压低能量。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"


def KL_gauss(m, s, mu, sigma):
    return np.log(sigma / s) + (s * s + (m - mu) ** 2) / (2 * sigma * sigma) - 0.5


def entropy_term(s):
    return 0.5 * np.log(2 * np.pi * np.e * s * s)      # H(q_phi)


def cross_energy(m, s, mu, sigma):
    return ((m - mu) ** 2 + s * s) / (2 * sigma * sigma)


def logZ(sigma):
    return 0.5 * np.log(2 * np.pi) + np.log(sigma)


mu, sigma = 0.5, 1.0

# ---------- 1. KL 的三项分解 ----------
ss = np.linspace(0.15, 2.5, 200)
kl = KL_gauss(mu, ss, mu, sigma)
decomp = -entropy_term(ss) + cross_energy(mu, ss, mu, sigma) + logZ(sigma)
decomp_err = np.max(np.abs(kl - decomp))

# ---------- 2. 最优尺度：-H 与 E[U] 的平衡 ----------
idx_opt = np.argmin(kl)
s_opt = ss[idx_opt]
# 解析：d/ds[-H + E] = -1/s + s/sigma^2 = 0 -> s=sigma
grid = np.linspace(0.05, 3.0, 5000)
kl_grid = KL_gauss(mu, grid, mu, sigma)
s_argmin = grid[np.argmin(kl_grid)]
terms_at = {}
for s0 in (0.5, 1.0, 2.0):
    terms_at[s0] = (-entropy_term(s0), cross_energy(mu, s0, mu, sigma), logZ(sigma),
                    KL_gauss(mu, s0, mu, sigma))

# ---------- 3. 均值方向 ----------
ms = np.linspace(-1.0, 2.0, 4001)
kl_m = KL_gauss(ms, sigma, mu, sigma)
m_argmin = ms[np.argmin(kl_m)]

# ---------- 4. -H 换成互信息：确定生成器加小噪声 ----------
a = 1.0
taus = np.array([1.0, 0.5, 0.2, 0.1, 0.05, 0.01])
mutual = 0.5 * np.log(1 + a * a / taus ** 2)
Hx = 0.5 * np.log(2 * np.pi * np.e * (a * a + taus ** 2))
Hxz = 0.5 * np.log(2 * np.pi * np.e * taus ** 2)

print("=== KL 分解 ===")
print("三项之和与闭式 KL 的最大绝对误差 = %.3e" % decomp_err)
print("KL 在 s=0.5/1/2 的值 = %.9f / %.9f / %.9f" %
      tuple(terms_at[s][3] for s in (0.5, 1.0, 2.0)))
for s0 in (0.5, 1.0, 2.0):
    t = terms_at[s0]
    print("s=%.1f: -H=%.9f, E[U]=%.9f, logZ=%.9f, 和=%.9f" %
          (s0, t[0], t[1], t[2], t[0] + t[1] + t[2]))
print()
print("=== 最优尺度与均值 ===")
print("数值最优 s = %.6f（理论 sigma = %.1f），KL 最小值 = %.3e" %
      (s_argmin, sigma, KL_gauss(mu, s_argmin, mu, sigma)))
print("数值最优 m = %.6f（理论 mu = %.1f）" % (m_argmin, mu))
print()
print("=== 熵 -> 互信息 ===")
for tau, I, hx, hxz in zip(taus, mutual, Hx, Hxz):
    print("tau=%.2f: H(X)=%.6f, H(X|Z)=%.6f, I(X;Z)=%.6f" % (tau, hx, hxz, I))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
ax.plot(ss, -entropy_term(ss), label=r"$-H(q_\phi)$")
ax.plot(ss, cross_energy(mu, ss, mu, sigma), label=r"$\mathbb{E}_{q_\phi}[U_\theta]$")
ax.plot(ss, np.full_like(ss, logZ(sigma)), "--", label=r"$\log Z_\theta$")
ax.plot(ss, kl, "k-", lw=2, label=r"$\mathrm{KL}$")
ax.axvline(sigma, color="gray", ls=":", lw=1)
ax.set_xlabel(r"生成分布标准差 $s$"); ax.set_ylabel("值")
ax.set_title("KL = 熵项 + 能量项 + 常数"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
M, S = np.meshgrid(np.linspace(-1.0, 2.0, 160), np.linspace(0.3, 2.0, 160))
Z = KL_gauss(M, S, mu, sigma)
cs = ax.contour(M, S, Z, levels=25, cmap="viridis")
ax.plot(mu, sigma, "r*", ms=12, label=r"$(\mu,\sigma)$")
ax.set_xlabel(r"$m$"); ax.set_ylabel(r"$s$")
ax.set_title("生成器目标的唯一极小点"); ax.legend(); ax.grid(alpha=0.2)
plt.colorbar(cs, ax=ax, shrink=0.85)

ax = axes[2]
ax.loglog(taus, mutual, "o-", label=r"$I(X;Z)$")
ax.loglog(taus, np.log(1 / taus), "--", color="gray", label=r"$\log(1/\tau)$")
ax.set_xlabel(r"噪声尺度 $\tau$"); ax.set_ylabel("互信息")
ax.set_title(r"$\tau\to0$ 时 $I(X;Z)\sim\log(1/\tau)$"); ax.legend(); ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_05_10_energy_gan_analysis_sampling.png", dpi=150)
print("saved fig_05_10_energy_gan_analysis_sampling.png")
