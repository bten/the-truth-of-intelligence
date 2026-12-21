# -*- coding: utf-8 -*-
"""
从贝叶斯观点看 VAE：重构项与 KL 项的精确分工
（苏剑林《变分自编码器（二）：从贝叶斯观点出发》 https://spaces.ac.cn/archives/5343）

不绕后验，直接逼近联合分布 p(x,z)=p̃(x)p(z|x) 与 q(x,z)=q(z)q(x|z)：

    KL(p(x,z)||q(x,z)) = E_x[ E_{z|x}[-log q(x|z)] + KL(p(z|x)||q(z)) ] + 常数,
    常数 = E_x[log p̃(x)].

所以「重构项 + KL 项」不是两个可以分开调的 loss，而是同一个联合 KL 的两块。
本脚本：
  1) 在离散联合分布上核验该恒等式与 L >= -E[log p̃(x)] 的下界；
  2) 说明 q(x|z) 取伯努利还是固定方差高斯，直接决定重构项是交叉熵还是 MSE；
  3) 用二维高斯数据和一维隐变量训练线性高斯 VAE，扫描 KL 权重 beta，
     画出重构误差—KL 的权衡曲线。
运行：python ch10_vae_bayes.py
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

rng = np.random.default_rng(5343)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 联合分布的 KL 恒等式（离散、可精确求和）
# ----------------------------------------------------------------------
print("=== 联合 KL 的分解恒等式 ===")
KX, KZ = 4, 3
p_data = rng.dirichlet(np.ones(KX))
p_zx = rng.dirichlet(np.ones(KZ), size=KX)       # p(z|x)，每行一个分布
q_z = rng.dirichlet(np.ones(KZ))
q_xz = rng.dirichlet(np.ones(KX), size=KZ)       # q(x|z)，每行一个分布

P = p_data[:, None] * p_zx                       # p(x,z)
Q = q_z[None, :] * q_xz.T                        # q(x,z) = q(z)q(x|z)
kl_direct = np.sum(P * np.log(P / Q))
L = np.sum(P * np.log(p_zx / (q_z[None, :] * q_xz.T)))
const = np.sum(p_data * np.log(p_data))
print("直接 KL(p||q) = %.12f" % kl_direct)
print("L + E[log p(x)] = %.12f" % (L + const))
print("残差 = %.3e" % abs(kl_direct - (L + const)))
print("L = %.12f，下界 -E[log p(x)] = %.12f，L - 下界 = %.3e"
      % (L, -const, L + const))

# ----------------------------------------------------------------------
# 2. q(x|z) 的选择：伯努利 -> 交叉熵，高斯 -> MSE
# ----------------------------------------------------------------------
print("\n=== 重构项：交叉熵 vs MSE ===")
# 二值数据 x=1，解码器给出 rho = P(x=1|z)
for rho in (0.99, 0.5, 0.01):
    bce = -np.log(rho)
    mse = 0.5 * (1.0 - rho) ** 2          # 固定方差 sigma^2=1 的高斯负对数似然（差常数）
    g_bce = -1.0 / rho
    g_mse = -(1.0 - rho)
    print("rho=%.2f：BCE=%.6f，MSE=%.6f；|dBCE/drho|=%.4f，|dMSE/drho|=%.4f，梯度比 %.1f"
          % (rho, bce, mse, abs(g_bce), abs(g_mse), abs(g_bce) / abs(g_mse)))

# ----------------------------------------------------------------------
# 3. beta 扫描：二维高斯数据、一维隐变量的线性高斯 VAE
# ----------------------------------------------------------------------
print("\n=== beta 扫描：重构误差与 KL 的权衡 ===")
COV = np.array([[1.0, 0.9], [0.9, 1.0]])
eig = np.linalg.eigvalsh(COV)
TR = np.trace(COV)


def exact_elbo(beta, steps=30000, lr=0.01):
    """线性高斯 VAE 的精确 ELBO：
       q(z|x)=N(a^T x, e^l)，p(x|z)=N(w z, I)，数据 x~N(0, Sigma)。
       J = 0.5*E||x-w z||^2 + log(2pi) + beta*KL，用 Adam 求最优。
    """
    a = np.array([0.1, 0.1])          # A^T，形状 (2,)
    w = np.array([1.0, 1.0])
    l = 0.0
    ma, va = np.zeros(2), np.zeros(2)
    mw, vw = np.zeros(2), np.zeros(2)
    ml, vl = 0.0, 0.0
    for t in range(1, steps + 1):
        Sa = COV @ a
        Sw = COV @ w
        aa = a @ Sa                    # A Sigma A^T
        ww = w @ w
        e = np.exp(l)
        ga = (ww + beta) * Sa - Sw     # dJ/da = (|w|^2+beta) Sigma a - Sigma w
        gw = -Sa + w * aa + e * w      # dJ/dw = -Sigma a + w(a Sigma a) + e^l w
        gl = 0.5 * e * ww + 0.5 * beta * (e - 1.0)
        ma = 0.9 * ma + 0.1 * ga
        va = 0.999 * va + 0.001 * ga ** 2
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw ** 2
        ml = 0.9 * ml + 0.1 * gl
        vl = 0.999 * vl + 0.001 * gl ** 2
        a -= lr * (ma / (1 - 0.9 ** t)) / (np.sqrt(va / (1 - 0.999 ** t)) + 1e-8)
        w -= lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        l -= lr * (ml / (1 - 0.9 ** t)) / (np.sqrt(vl / (1 - 0.999 ** t)) + 1e-8)
        a = np.clip(a, -50.0, 50.0)
        w = np.clip(w, -50.0, 50.0)
        l = np.clip(l, -30.0, 10.0)
    Sa = COV @ a
    aa = a @ Sa
    e = np.exp(l)
    recon_sum = TR - 2 * (w @ Sa) + (w @ w) * aa
    kl = 0.5 * (aa + e - l - 1.0)
    loss = 0.5 * (recon_sum + e * (w @ w)) + beta * kl
    return recon_sum / 2.0, kl, loss


betas = np.array([0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2])
mse_list, kl_list, loss_list = [], [], []
for b in betas:
    m, k, l = exact_elbo(b)
    mse_list.append(m)
    kl_list.append(k)
    loss_list.append(l)
    print("beta=%6.2f：每维 MSE=%.6f，KL=%.6f，总损失=%.6f" % (b, m, k, l))
mse_list = np.array(mse_list); kl_list = np.array(kl_list)
print("数据协方差特征值 %.4f, %.4f；trace/2=%.4f，最小特征值/2=%.4f"
      % (eig[1], eig[0], np.trace(COV) / 2, eig[0] / 2))
print("最大可达 KL（=0.5*log(lambda1/lambda2)）= %.6f"
      % (0.5 * np.log(eig[1] / eig[0])))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
ax.plot(kl_list, mse_list, "o-", lw=2, color="#4C72B0")
for b, k, m in zip(betas, kl_list, mse_list):
    if b in (0.3, 0.5, 1.0, 1.5, 2.2):
        ax.annotate(r"$\beta=%g$" % b, (k, m), textcoords="offset points",
                    xytext=(6, 5), fontsize=7)
ax.axhline(eig[0] / 2, color="gray", ls="--", lw=1.1)
ax.text(0.04, eig[0] / 2 + 0.03, "残差下界 $\\lambda_2/2$", fontsize=8, color="gray")
ax.set_xlabel("KL（nats）")
ax.set_ylabel("每维重构 MSE")
ax.set_title("重构误差—KL 的权衡前沿")
ax.grid(alpha=0.3)

ax = axes[1]
ax.semilogx(betas, mse_list, "o-", lw=2, color="#4C72B0", label="每维 MSE")
ax.semilogx(betas, kl_list, "s-", lw=2, color="#C44E52", label="KL")
ax.set_xlabel(r"KL 权重 $\beta$")
ax.set_ylabel("数值")
ax.set_title(r"$\beta$ 增大：KL 被压小、重构变差")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))

ax = axes[2]
rho = np.linspace(0.01, 0.999, 600)
ax.plot(rho, -np.log(rho), lw=2, color="#C44E52", label="伯努利：$-\\log\\rho$")
ax.plot(rho, 0.5 * (1 - rho) ** 2, lw=2, color="#4C72B0", label="高斯：$(1-\\rho)^2/2$")
ax.set_yscale("log")
ax.set_ylim(bottom=1e-5)
ax.set_xlabel(r"解码器输出 $\rho=P(x=1|z)$（真值 $x=1$）")
ax.set_ylabel("重构损失")
ax.set_title("二值数据上交叉熵与 MSE 的分工")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_10_vae_bayes.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_05_10_vae_bayes.png")
