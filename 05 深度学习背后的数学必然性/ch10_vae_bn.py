# -*- coding: utf-8 -*-
"""VAE + BN：批归一化如何给 KL 散度装上一个正的下界。

对 q(z)=N(0,1)、p(z|x)=N(mu,sigma^2)，有
    KL = 1/2 sum_j (mu_j^2 + sigma_j^2 - log sigma_j^2 - 1)
       >= 1/2 sum_j mu_j^2.
若 mu 经过 BN，batch 内均值为 beta、方差为 gamma^2，则
    E[KL] >= d/2 (beta^2 + gamma^2).
固定 gamma>0，KL 就永远不可能降到 0，posterior collapse 被从结构上排除。
若 mu 与 sigma 都过 BN 并取 beta=0，则二阶矩约束给出 gamma_mu^2+gamma_sigma^2=1；
作者用 sigmoid 参数化保证该恒等式成立。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["axes.unicode_minus"] = False
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
except Exception:
    pass

out_dir = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)
d = 16
n = 4096
tau = 0.5


def gammas(theta):
    s = 1.0 / (1.0 + np.exp(-theta))
    return tau + (1.0 - tau) * s, (1.0 - tau) * (1.0 - s)


print("=== VAE + BN 的 KL 下界 ===")
for theta in [-4.0, -2.0, 0.0, 2.0, 4.0]:
    gm2, gs2 = gammas(theta)
    print("theta=%+4.1f  gamma_mu^2=%.6f  gamma_sigma^2=%.6f  和=%.12f"
          % (theta, gm2, gs2, gm2 + gs2))

theta0 = 0.0
gm2, gs2 = gammas(theta0)
print("theta=0: d/2*gamma_mu^2 = %.6f" % (d / 2.0 * gm2))
print("五种 theta 下 gamma_mu^2+gamma_sigma^2-1 的最大绝对值=%.3e"
      % max(abs(gammas(th)[0] + gammas(th)[1] - 1.0) for th in [-4, -2, 0, 2, 4]))

# 构造一批编码器输出：mu 在 batch 上标准化后乘 gamma_mu；sigma^2 的均值乘 gamma_sigma^2
mu_raw = rng.normal(size=(n, d)) * 0.01
s_raw = np.exp(rng.normal(size=(n, d)) * 0.1)
mu_bn = (mu_raw - mu_raw.mean(0)) / mu_raw.std(0) * np.sqrt(gm2)
sigma_bn = s_raw / np.sqrt((s_raw ** 2).mean(0)) * np.sqrt(gs2)

kl_bn = 0.5 * np.sum(mu_bn ** 2 + sigma_bn ** 2 - np.log(sigma_bn ** 2) - 1.0, axis=1)
print("BN 后：E[mu^2]=%.6f  E[sigma^2]=%.6f  平均 KL=%.6f（下界 %.6f）"
      % (np.mean(mu_bn ** 2), np.mean(sigma_bn ** 2), kl_bn.mean(), d / 2.0 * gm2))

# 没有 BN 的塌缩：mu -> 0、sigma -> 1，KL 可以任意小
std_list = np.array([1.0, 0.1, 0.01, 0.001])
kl_collapse = 0.5 * d * std_list ** 2
print("无 BN 的 mu 标准差扫描：%s" % " / ".join("%.3e" % v for v in kl_collapse))
print("无 BN（std=0.001, sigma=1）平均 KL=%.3e" % kl_collapse[-1])

# BN 与 LN 的差别：LN 把每个样本的均值方向删掉，样本均值方差恒为 0
mu_ln = (mu_raw - mu_raw.mean(1, keepdims=True)) / mu_raw.std(1, keepdims=True) * np.sqrt(gm2)
var_mean_bn = np.var(mu_bn.mean(1))
var_mean_ln = np.var(mu_ln.mean(1))
cov_bn = np.cov(mu_bn.T)
cov_ln = np.cov(mu_ln.T)
print("样本均值的方差：BN=%.6f  LN=%.3e" % (var_mean_bn, var_mean_ln))
print("协方差最小特征值：BN=%.6f  LN=%.3e"
      % (np.linalg.eigvalsh(cov_bn)[0], np.linalg.eigvalsh(cov_ln)[0]))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
theta_grid = np.linspace(-6, 6, 400)
gm_grid = np.array([gammas(x)[0] for x in theta_grid])
gs_grid = np.array([gammas(x)[1] for x in theta_grid])
ax.plot(theta_grid, gm_grid, lw=2, label=r"$\gamma_\mu^2$")
ax.plot(theta_grid, gs_grid, lw=2, label=r"$\gamma_\sigma^2$")
ax.plot(theta_grid, gm_grid + gs_grid, lw=1.5, ls="--", label="和")
ax.set_xlabel(r"$\theta$")
ax.set_ylabel("方差")
ax.set_title(r"$\gamma_\mu^2+\gamma_\sigma^2=1$")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1]
ax.loglog(std_list, kl_collapse, "o-", lw=2, label="无 BN")
ax.axhline(d / 2.0 * gm2, color="C1", ls="--", lw=2, label="BN 下界")
ax.set_xlabel(r"$\mu$ 的标准差")
ax.set_ylabel("平均 KL")
ax.set_title("KL 消失与 BN 地板")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.hist(mu_bn.mean(1), bins=40, alpha=0.6, density=True, label="BN")
ax.hist(mu_ln.mean(1), bins=40, alpha=0.6, density=True, label="LN")
ax.set_xlabel("每个样本的均值")
ax.set_ylabel("密度")
ax.set_title("BN 保留样本间均值，LN 把它抹掉")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_10_vae_bn.png"), dpi=150)
print("\n图已保存：fig_05_10_vae_bn.png")
