# -*- coding: utf-8 -*-
"""
从去噪自编码器到生成模型：最优解就是得分
（苏剑林《从去噪自编码器到生成模型》 https://spaces.ac.cn/archives/7038）

设 x~p，eps~N(0, sigma^2)，则平方损失下的最优去噪器是条件均值

    r(y) = E[x|y] = y + sigma^2 * grad_y log p_hat(y),
    p_hat = p * N(0, sigma^2).

所以"去噪残差 / sigma^2"就是 p_hat 的得分。有了得分就有两条生成路线：
  (a) Langevin 采样 p_hat，再送入 r 去噪；
  (b) 训练生成器 G，最小化 KL(q_hat || p_hat)；用两个能量 E_q、E_p 表示
      log q_hat、log p_hat 后，目标化为 E[E_q(G(z)+eps) - E_p(G(z)+eps)]，
      两者的未知常数在差值中抵消。
本脚本在一维高斯混合上核验恒等式、两条路线与"逐点去噪会压窄分布"这一代价。
运行：python ch10_dae_generative.py
"""

import os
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

rng = np.random.default_rng(7038)
out_dir = os.path.dirname(os.path.abspath(__file__))

W = np.array([0.5, 0.5])
MU = np.array([-2.0, 2.0])
S0 = 0.6          # 数据本身的标准差
SIG = 0.4         # 加性高斯噪声
V = S0 ** 2 + SIG ** 2
TAU2 = 1.0 / (1.0 / S0 ** 2 + 1.0 / SIG ** 2)


def normal_pdf(x, m, v):
    return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)


def p0(x):
    return sum(w * normal_pdf(x, m, S0 ** 2) for w, m in zip(W, MU))


def p_hat(x):
    return sum(w * normal_pdf(x, m, V) for w, m in zip(W, MU))


def posterior(x):
    num = np.stack([w * normal_pdf(x, m, V) for w, m in zip(W, MU)], axis=-1)
    return num / num.sum(axis=-1, keepdims=True)


def score_hat(x):
    r = posterior(x)
    comp = np.stack([-(x - m) / V for m in MU], axis=-1)
    return np.sum(r * comp, axis=-1)


def denoiser(x):
    r = posterior(x)
    m_post = np.stack([(m / S0 ** 2 + x / SIG ** 2) / (1 / S0 ** 2 + 1 / SIG ** 2)
                       for m in MU], axis=-1)
    return np.sum(r * m_post, axis=-1)


def sample_p0(n):
    k = rng.choice(2, size=n, p=W)
    return MU[k] + S0 * rng.normal(size=n)


def tv_hist(samples, density, lo, hi, bins=120):
    h, e = np.histogram(samples, bins=bins, range=(lo, hi), density=True)
    c = 0.5 * (e[:-1] + e[1:])
    return 0.5 * np.sum(np.abs(h - density(c))) * (hi - lo) / bins


grid = np.linspace(-8, 8, 100001)
ph = p_hat(grid)
sc = score_hat(grid)
dd = denoiser(grid)

print("=== 恒等式 r(y)-y = sigma^2 * score ===")
resid = dd - grid - SIG ** 2 * sc
print("网格上 max|r(y)-y-sigma^2*score| = %.3e" % np.max(np.abs(resid)))

print("\n=== 最优去噪器的均方误差 ===")
score_sq = np.trapezoid(ph * sc ** 2, grid)
mse_id = SIG ** 2
mse_opt = SIG ** 2 - SIG ** 4 * score_sq
x_mc = sample_p0(200000)
y_mc = x_mc + SIG * rng.normal(size=200000)
mse_mc = np.mean((denoiser(y_mc) - x_mc) ** 2)
print("恒等映射 MSE = %.6f（=sigma^2）" % mse_id)
print("最优去噪 MSE = sigma^2 - sigma^4 E[score^2] = %.6f" % mse_opt)
print("20 万样本蒙特卡洛 MSE = %.6f" % mse_mc)
print("只算簇内方差 tau^2 = %.6f（不是总 MSE）" % TAU2)
print("E[score] = %.3e，E[score^2] = %.6f"
      % (np.trapezoid(ph * sc, grid), score_sq))

print("\n=== Langevin 采样 ===")
NCHAIN, STEPS, EPS = 20000, 250, 0.02
k0 = rng.choice(2, size=NCHAIN, p=W)
y = MU[k0] + np.sqrt(V) * rng.normal(size=NCHAIN)   # 直接从 p_hat 出发
for _ in range(STEPS):
    y = y + 0.5 * EPS * score_hat(y) + np.sqrt(EPS) * rng.normal(size=NCHAIN)
print("p_hat 的均值/标准差：采样 %.6f/%.6f，理论 %.6f/%.6f"
      % (y.mean(), y.std(), 0.0, np.sqrt(V + 4.0)))
print("Langevin 250 步后到 p_hat 的 TV 距离 = %.6f"
      % tv_hist(y, p_hat, -8, 8))

x_den = denoiser(y)
print("逐点去噪后的均值/标准差：%.6f/%.6f；真实 p0 为 %.6f/%.6f"
      % (x_den.mean(), x_den.std(), 0.0, np.sqrt(S0 ** 2 + 4.0)))
print("去噪样本到 p0 的 TV 距离 = %.6f" % tv_hist(x_den, p0, -8, 8))
print("理论收缩因子 s0^2/(s0^2+sigma^2) = %.6f" % (S0 ** 2 / V))

print("\n=== 两个能量的常数规范 ===")
z = rng.normal(size=20000)
y0 = z + SIG * rng.normal(size=20000)
Ep = np.log(p_hat(y0) + 1e-300)
Eq = np.log(p_hat(y0) + 1e-300)
J0 = np.mean(Eq - Ep)
print("J(0,0) = %.3e" % J0)
print("J(c,c)-J(0,0)，c=3：%.3e" % (np.mean((Eq + 3) - (Ep + 3)) - J0))
print("J(0,1)-J(0,0)：%.6f" % (np.mean(Eq - (Ep + 1)) - J0))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
ax.plot(grid, p0(grid), label=r"$p(x)$", color="#4C72B0")
ax.plot(grid, ph, label=r"$\hat p(x)=p*N(0,\sigma^2)$", color="#DD8452")
ax2 = ax.twinx()
ax2.plot(grid, sc, lw=1.0, alpha=0.65, color="#55A868", label=r"$\nabla\log\hat p$")
ax2.set_ylabel(r"得分 $\nabla\log\hat p(x)$", color="#55A868")
ax.set_xlabel("x")
ax.set_ylabel("概率密度")
ax.set_title("加噪后的分布与得分")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(grid, dd - grid, lw=2, label=r"$r(y)-y$", color="#C44E52")
ax.plot(grid, SIG ** 2 * sc, "--", lw=1.5, label=r"$\sigma^2\nabla\log\hat p(y)$",
        color="#8172B3")
ax.set_xlabel("y")
ax.set_title("最优去噪残差就是缩放后的得分")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[2]
bins = np.linspace(-7, 7, 100)
ax.hist(y, bins=bins, density=True, histtype="step", lw=1.4,
        color="#4C72B0", label=r"Langevin $\to\hat p$")
ax.hist(x_den, bins=bins, density=True, histtype="step", lw=1.4,
        color="#C44E52", label=r"逐点去噪 $\to$ 偏窄")
ax.plot(grid, p0(grid), color="black", lw=1.8, label=r"真实 $p$")
ax.set_xlim(-6, 6)
ax.set_xlabel("x")
ax.set_title("去噪是条件均值，方差必然收缩")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_10_dae_generative.png"), dpi=150)
print("\n图已保存：fig_05_10_dae_generative.png")
