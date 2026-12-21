# -*- coding: utf-8 -*-
"""从几何视角理解 VAE：为什么每个样本必须从一个点变成一个椭圆。

AE 把 x 压成一个点 z=E(x)；VAE 把每个点换成一个高斯"椭圆"
    q(z|x)=N(mu(x), diag(sigma^2(x)))，重参数化 z=mu+sigma*eps。
损失为
    ||x-D(z)||^2 + sum_i 0.5*(mu_i^2 + sigma_i^2 - log sigma_i^2 - 1).
第二项正是 KL(q(z|x)||N(0,I))。本脚本在 d=2、解码器取恒等映射的
可解析玩具模型上，验证：

  1) KL 的形状项 0.5*(sigma^2-1-log sigma^2) 在 sigma=1 取唯一最小值 0，
     且 sigma^2-1-log sigma^2 >= 0；
  2) 重构项把 sigma 往 0 拉，KL 把 sigma 往 1 拉，最优 sigma^2=beta/(beta+2)；
  3) 点覆盖不了圆环（测度为零），椭圆才能覆盖；N 个半径 sigma 的弧
     覆盖单位圆的必要条件是 N*sigma >= pi。

运行：python ch10_vae_geometry.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(7725)
d = 2


def kl_iso(mu_norm2, sigma2):
    """d=2 各向同性高斯后验到 N(0,I) 的 KL。"""
    return 0.5 * mu_norm2 + (sigma2 - np.log(sigma2) - 1.0)


def kl_shape(sigma2):
    """形状项的一半（每个维度）：0.5*(sigma^2-1-log sigma^2)。"""
    return 0.5 * (sigma2 - np.log(sigma2) - 1.0)


# ---------------- 1) KL 形状项的最小值 ----------------
grid = np.linspace(0.05, 2.5, 400)
shape = kl_shape(grid)
i_min = np.argmin(shape)
print("[形状项] 数值最小点 sigma^2=%.4f（理论 1），最小值=%.3e"
      % (grid[i_min], shape[i_min]))
print("[形状项] sigma^2=0.25/1/2 时分别为 %.6f / %.6f / %.6f"
      % (kl_shape(0.25), kl_shape(1.0), kl_shape(2.0)))

# ---------------- 2) beta 控制的重构-KL 平衡 ----------------
# 恒等解码器：recon=||x-mu||^2+2*sigma^2，KL=0.5||mu||^2+(sigma^2-log sigma^2-1)
betas = np.array([0.1, 0.3, 1.0, 3.0, 10.0])
sigma2_opt = betas / (betas + 2.0)
sigma_opt = np.sqrt(sigma2_opt)
mu_ratio = 2.0 / (2.0 + betas)
print("[平衡] beta=0.1/1/10 时 sigma^2=%.4f/%.4f/%.4f，sigma=%.4f/%.4f/%.4f"
      % (sigma2_opt[0], sigma2_opt[2], sigma2_opt[4],
         sigma_opt[0], sigma_opt[2], sigma_opt[4]))
print("[平衡] 对应的 mu/x 比例=%.4f/%.4f/%.4f"
      % (mu_ratio[0], mu_ratio[2], mu_ratio[4]))

# 用 beta=1 的闭式解核对 KL 与蒙特卡洛
beta = 1.0
s2 = beta / (beta + 2.0)
s = np.sqrt(s2)
mu = np.array([2.0 / (2.0 + beta), 0.0])   # x=(1,0)
z = mu + s * rng.normal(size=(400000, 2))
logq = -np.sum((z - mu) ** 2, axis=1) / (2 * s2) - np.log(2 * np.pi * s2)
logp = -np.sum(z ** 2, axis=1) / 2 - np.log(2 * np.pi)
kl_mc = np.mean(logq - logp)
kl_exact = kl_iso(mu @ mu, s2)
print("[KL核对] beta=1: 闭式=%.6f，蒙特卡洛=%.6f，差=%.2e"
      % (kl_exact, kl_mc, abs(kl_exact - kl_mc)))

# 中心项：mu=x 与 mu=0 两种选择的代价
kl_center_x = 0.5 * 1.0
print("[中心项] mu=x 时中心 KL=%.4f，mu=0 时为 0；但重构项分别为 0 与 1"
      % kl_center_x)

# ---------------- 3) 点 vs 椭圆：覆盖单位圆 ----------------
Ns = np.array([3, 4, 6, 8, 12])
print("[覆盖] 单位圆上 N 个点、每个椭圆 1-sigma 半宽 sigma：")
for N in Ns:
    cov1 = min(1.0, N * sigma_opt[2] / np.pi)
    cov10 = min(1.0, N * sigma_opt[4] / np.pi)
    print("  N=%2d  beta=1 覆盖率=%.4f  beta=10 覆盖率=%.4f"
          % (N, cov1, cov10))

# 先验质量落在圆环 ||z|-1|<sigma 内的概率（d=2：r^2~Exp(1)）
def annulus_mass(sig):
    return np.exp(-max(0.0, 1 - sig) ** 2) - np.exp(-(1 + sig) ** 2)

print("[先验质量] sigma=0.577/0.913/1.0 时圆环概率=%.4f/%.4f/%.4f"
      % (annulus_mass(0.577), annulus_mass(0.913), annulus_mass(1.0)))

# ---------------- 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
ax.plot(grid, shape, lw=2)
ax.axvline(1.0, color="k", ls="--", lw=1, label=r"$\sigma^2=1$")
ax.set_xlabel(r"$\sigma^2$"); ax.set_ylabel(r"$\frac{1}{2}(\sigma^2-1-\log\sigma^2)$")
ax.set_title("(a) KL 形状项：唯一零点在 $\\sigma=1$")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
bs = np.logspace(-1, 1.3, 100)
ax.plot(bs, np.sqrt(bs / (bs + 2)), label=r"$\sigma^*=\sqrt{\beta/(\beta+2)}$")
ax.plot(bs, 2 / (2 + bs), label=r"$\mu^*/x=2/(2+\beta)$")
ax.set_xscale("log"); ax.set_xlabel(r"$\beta$"); ax.set_ylabel("optimal value")
ax.set_title("(b) 重构拉小椭圆，KL 拉回单位圆")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

ax = axes[2]
theta = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(theta), np.sin(theta), "k--", lw=1, label="data circle")
for N, c in zip([4, 6], ["tab:orange", "tab:blue"]):
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False)
    ax.scatter(np.cos(ang), np.sin(ang), s=30, color=c)
    for a in ang:
        tt = np.linspace(a - s, a + s, 30)
        ax.plot(np.cos(tt), np.sin(tt), color=c, lw=2, alpha=0.7)
ax.set_aspect("equal"); ax.set_title("(c) $N$ 个 $\\sigma$-弧覆盖单位圆")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_vae_geometry.png", dpi=150, bbox_inches="tight")
plt.close()
print("图片已保存: fig_05_10_vae_geometry.png")
