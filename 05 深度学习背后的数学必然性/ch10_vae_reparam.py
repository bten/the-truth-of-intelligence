# -*- coding: utf-8 -*-
"""
VAE 原来是这么一回事：从不可积的边缘分布到重参数化梯度
（苏剑林《变分自编码器（一）：原来是这么一回事》 https://spaces.ac.cn/archives/5253）

模型 p(x) = ∫ p(x|z)p(z) dz 里的积分一般没有闭式，于是用 ELBO：

    log p(x) >= E_{q(z|x)}[log p(x|z)] - KL(q(z|x) || p(z)).

ELBO 对编码器参数求梯度时，采样 z ~ q(z|x) 这一步不可导。两种写法：
  (a) 重参数化：z = mu + sigma * eps, eps ~ N(0,1)，梯度穿过 mu、sigma；
  (b) score-function（REINFORCE）：grad E[f(z)] = E[(z-mu)/sigma^2 * f(z)]，
      只用到 f 的取值，与 f 是否可导无关，但方差随 sigma 变小而膨胀。
本脚本核验重参数化的分布恒等式与 ELBO 的紧致性，并在双峰对数密度上
比较两种梯度估计的偏差、方差（随 sigma 的变化）与优化行为。
运行：python ch10_vae_reparam.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(5253)
out_dir = os.path.dirname(os.path.abspath(__file__))

# Gauss-Hermite 节点：E_{z~N(mu,s^2)}[g(z)] = (1/sqrt(pi)) * sum w_i g(mu + sqrt(2) s x_i)
GH_X, GH_W = np.polynomial.hermite.hermgauss(200)


def normal_pdf(x, m, v):
    return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)


# ----------------------------------------------------------------------
# 1. 重参数化的分布恒等式
# ----------------------------------------------------------------------
print("=== 重参数化 z = mu + sigma * eps 的分布 ===")
MU0, SD0 = 0.7, 1.3
n_s = 400000
z_rep = MU0 + SD0 * rng.normal(size=n_s)
print("样本均值 %.6f（理论 %.1f），样本标准差 %.6f（理论 %.1f）"
      % (z_rep.mean(), MU0, z_rep.std(), SD0))
print("P(|z-mu|<sigma) = %.6f（理论 0.682689）" % np.mean(np.abs(z_rep - MU0) < SD0))

# ----------------------------------------------------------------------
# 2. ELBO 是 log p(x) 的下界：一维非线性解码器
# ----------------------------------------------------------------------
print("\n=== ELBO 的紧致性 ===")
THETA, SD_LIK, X_OBS = 1.5, 0.5, 1.0


def log_px(x):
    # log ∫ N(x; theta*tanh(z), sd^2) N(z;0,1) dz
    z = np.sqrt(2.0) * GH_X
    vals = np.log(normal_pdf(x, THETA * np.tanh(z), SD_LIK ** 2))
    return np.log(np.sum(GH_W * np.exp(vals)) / np.sqrt(np.pi))


def elbo(m, s):
    # E_q[log p(x|z)] - KL(q || N(0,1))
    z = m + np.sqrt(2.0) * s * GH_X
    e_loglik = np.sum(GH_W * np.log(normal_pdf(X_OBS, THETA * np.tanh(z),
                                               SD_LIK ** 2))) / np.sqrt(np.pi)
    kl = 0.5 * (m ** 2 + s ** 2 - np.log(s ** 2) - 1.0)
    return e_loglik - kl


ms = np.linspace(-3.0, 3.0, 241)
ss = np.linspace(0.05, 3.0, 150)
best = (-1e9, 0.0, 0.0)
for m in ms:
    for s in ss:
        v = elbo(m, s)
        if v > best[0]:
            best = (v, m, s)
logp = log_px(X_OBS)
print("log p(x=1) = %.6f" % logp)
print("最优 ELBO = %.6f（m=%.4f, s=%.4f）" % best)
print("ELBO 间隙 = %.6f（应 >= 0）" % (logp - best[0]))

# ----------------------------------------------------------------------
# 3. 两种梯度估计的方差：双峰对数密度的期望
# ----------------------------------------------------------------------
print("\n=== 重参数化梯度 vs score-function 梯度 ===")
P1, C1, C2, SC = 0.5, -3.0, 3.0, 0.7


def f_logmix(z):
    return np.log(P1 * normal_pdf(z, C1, SC ** 2) + (1 - P1) * normal_pdf(z, C2, SC ** 2))


def df_logmix(z):
    w1 = P1 * normal_pdf(z, C1, SC ** 2)
    w2 = (1 - P1) * normal_pdf(z, C2, SC ** 2)
    return (w1 * (-(z - C1) / SC ** 2) + w2 * (-(z - C2) / SC ** 2)) / (w1 + w2)


def F(mu, s):
    # E_{z~N(mu,s^2)}[f(z)]，Gauss-Hermite 数值积分
    z = mu + np.sqrt(2.0) * s * GH_X
    return np.sum(GH_W * f_logmix(z)) / np.sqrt(np.pi)


def dF_num(mu, s, h=1e-5):
    return (F(mu + h, s) - F(mu - h, s)) / (2 * h)


MU_T = 2.0
n_g = 200000
truth = dF_num(MU_T, 1.0)
eps = rng.normal(size=n_g)
g_path = df_logmix(MU_T + eps)
z_sc = MU_T + rng.normal(size=n_g)
g_score = (z_sc - MU_T) * f_logmix(z_sc)
print("mu=2, sigma=1 时真梯度（数值微分）= %.6f" % truth)
print("重参数化：均值 %.6f，标准差 %.6f" % (g_path.mean(), g_path.std()))
print("score-function：均值 %.6f，标准差 %.6f" % (g_score.mean(), g_score.std()))

# 方差随后验尺度的变化
sigmas = np.array([0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.5])
var_path, var_score = [], []
n_v = 120000
for sg in sigmas:
    e = rng.normal(size=n_v)
    gp = df_logmix(MU_T + sg * e)
    gs = e / sg * f_logmix(MU_T + sg * e)      # (z-mu)/sg^2 = e/sg
    var_path.append(gp.var(ddof=1))
    var_score.append(gs.var(ddof=1))
var_path = np.array(var_path)
var_score = np.array(var_score)
print("sigma=0.05 时标准差：重参数化 %.3f，score-function %.3f，比值 %.1f"
      % (np.sqrt(var_path[0]), np.sqrt(var_score[0]),
         np.sqrt(var_score[0] / var_path[0])))
print("sigma=1.00 时标准差：重参数化 %.3f，score-function %.3f，比值 %.1f"
      % (np.sqrt(var_path[-3]), np.sqrt(var_score[-3]),
         np.sqrt(var_score[-3] / var_path[-3])))

# 拟合 Var_score ~ sigma^(-k)：在小 sigma 区间取双对数斜率
slope = np.polyfit(np.log(sigmas[:5]), np.log(var_score[:5]), 1)[0]
print("小 sigma 区间 log Var_score 对 log sigma 的斜率 = %.3f（理论 -2）" % slope)

# ----------------------------------------------------------------------
# 4. 用两种梯度下降同一个目标，看收敛
# ----------------------------------------------------------------------
print("\n=== 优化 F(mu) 的收敛（sigma=0.05）===")
STEPS, BATCH, LR, SIG_OPT = 600, 128, 0.02, 0.05


def run(which, lr):
    mu = 2.0
    hist_f = []
    for _ in range(STEPS):
        e = rng.normal(size=BATCH)
        if which == "path":
            g = df_logmix(mu + SIG_OPT * e).mean()
        else:
            g = (e / SIG_OPT * f_logmix(mu + SIG_OPT * e)).mean()
        mu -= lr * g
        hist_f.append(F(mu, SIG_OPT))
    return mu, np.array(hist_f)


mu_path, hf_p = run("path", LR)
mu_score, hf_s = run("score", LR)
print("重参数化：%d 步后 mu = %.6f，F = %.6f" % (STEPS, mu_path, hf_p[-1]))
print("score-function：%d 步后 mu = %.6f，F = %.6f" % (STEPS, mu_score, hf_s[-1]))
print("参考 F(0)=%.6f，F(2)=%.6f" % (F(0.0, SIG_OPT), F(2.0, SIG_OPT)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

zz = np.linspace(-8, 8, 1200)
ax = axes[0]
for xv in (-1.0, 0.0, 1.0, 2.0):
    ax.plot(zz, normal_pdf(xv, THETA * np.tanh(zz), SD_LIK ** 2) * normal_pdf(zz, 0, 1),
            lw=1.6, label=r"$x=%g$" % xv)
ax.set_xlabel("z")
ax.set_ylabel(r"$p(x|z)p(z)$")
ax.set_title("被积函数没有闭式原函数")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.loglog(sigmas, var_path, "o-", lw=2, color="#4C72B0", label="重参数化")
ax.loglog(sigmas, var_score, "s-", lw=2, color="#C44E52", label="score-function")
ax.loglog(sigmas, var_score[0] * (sigmas / sigmas[0]) ** -2, "--", lw=1.2,
          color="black", label=r"$\propto\sigma^{-2}$")
ax.set_xlabel(r"后验标准差 $\sigma$")
ax.set_ylabel("梯度估计的方差")
ax.set_title(r"后验越紧，score-function 方差越大")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))

ax = axes[2]
fmin = F(0.0, SIG_OPT)
ax.plot(np.maximum(hf_p - fmin, 1e-4), lw=2, color="#4C72B0", label="重参数化")
ax.plot(np.maximum(hf_s - fmin, 1e-4), lw=2, color="#C44E52", label="score-function")
ax.axhline(1e-4, color="black", ls=":", lw=1.2, label=r"$F(\mu)-F(0)=10^{-4}$")
ax.set_xlabel("迭代步")
ax.set_ylabel(r"$F(\mu)-F(0)$")
ax.set_yscale("log")
ax.set_ylim(bottom=1e-5)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
ax.set_title("相同学习率下的收敛")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_10_vae_reparam.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_05_10_vae_reparam.png")
