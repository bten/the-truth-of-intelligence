# -*- coding: utf-8 -*-
"""
VAE 为什么能成：聚合后验匹配先验 + 互信息的双赢
（苏剑林《变分自编码器（三）：这样做为什么能成？》 https://spaces.ac.cn/archives/5383）

文章回答的是「为什么在后验里采样一个点就够」，并给出两阶段图像：
  第一阶段：逐样本后验 q(z|x) 收缩成小方差，z 与 x 近似一一对应；
  第二阶段：KL 项把所有 q(z|x) 揉在一起，迫使聚合后验
            q(z) = ∫ q(z|x) p(x) dx
  匹配先验 N(0,I)，于是从先验采样才能落到数据流形附近。
同时，重构项最大化 I(x;z)，与聚合匹配并不矛盾：两者是同一个 KL 的两个方向。
本脚本在二维线性高斯 VAE 上实际训练，跟踪：
  - 聚合后验的协方差（用全协方差公式 Σ_agg = Cov(mu) + E[diag(s^2)]）；
  - 聚合后验到 N(0,I) 的 KL；
  - 聚合互信息估计 I = 0.5 logdet Σ_agg - E Σ log s；
  - 逐样本后验的标准差与重构误差；
并对比 KL 权重过大时出现的后验坍缩（q(z|x) 退化成先验，I → 0）。
运行：python ch10_vae_why.py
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

rng = np.random.default_rng(5383)
out_dir = os.path.dirname(os.path.abspath(__file__))

# 数据：二维隐因子 + 小噪声
N, D, DZ = 5000, 2, 2
A = np.array([[1.0, 0.5], [0.0, 1.2]])
zt = rng.normal(size=(N, DZ))
X = zt @ A.T + 0.15 * rng.normal(size=(N, D))
X = X - X.mean(axis=0)


def aggregate_stats(Wm, bm, Wv, bv, Wd, bd):
    mu = X @ Wm + bm
    lv = X @ Wv + bv
    s = np.exp(0.5 * lv)
    cov_mu = np.cov(mu, rowvar=False, bias=True)
    Sigma = cov_mu + np.diag(np.mean(s ** 2, axis=0))
    sign, logdet = np.linalg.slogdet(Sigma)
    kl_agg = 0.5 * (np.trace(Sigma) + mu.mean(axis=0) @ mu.mean(axis=0)
                    - logdet - DZ)
    mutual = 0.5 * logdet - np.mean(np.sum(np.log(s), axis=1))
    xhat = mu @ Wd + bd
    mse = np.mean(np.sum((xhat - X) ** 2, axis=1)) / D
    return kl_agg, mutual, mse, s.mean()


def train(beta, steps=4000, batch=256, lr=0.01, every=50, seed=0):
    g = np.random.default_rng(seed)
    Wm = g.normal(scale=0.6, size=(D, DZ)); bm = np.zeros(DZ)
    Wv = g.normal(scale=0.1, size=(D, DZ)); bv = np.full(DZ, 0.5)
    Wd = g.normal(scale=0.2, size=(DZ, D)); bd = np.zeros(D)
    params = [Wm, bm, Wv, bv, Wd, bd]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    hist = {"step": [], "kl_agg": [], "mutual": [], "mse": [], "std": []}
    t = 0
    for it in range(steps + 1):
        if it % every == 0:
            k, mi, ms, sd = aggregate_stats(Wm, bm, Wv, bv, Wd, bd)
            hist["step"].append(it); hist["kl_agg"].append(k)
            hist["mutual"].append(mi); hist["mse"].append(ms)
            hist["std"].append(sd)
        if it == steps:
            break
        idx = g.integers(0, N, batch)
        xb = X[idx]
        mu = xb @ Wm + bm
        lv = xb @ Wv + bv
        s = np.exp(0.5 * lv)
        eps = g.normal(size=(batch, DZ))
        z = mu + s * eps
        xhat = z @ Wd + bd

        dx = 2.0 * (xhat - xb) / batch
        gWd = z.T @ dx
        gbd = dx.sum(axis=0)
        gz = dx @ Wd.T
        gmu = gz + beta * mu / batch
        glv = gz * eps * 0.5 * s + beta * 0.5 * (np.exp(lv) - 1.0) / batch
        grads = [xb.T @ gmu, gmu.sum(axis=0), xb.T @ glv, glv.sum(axis=0), gWd, gbd]

        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m1[i] = 0.9 * m1[i] + 0.1 * gr
            m2[i] = 0.999 * m2[i] + 0.001 * gr ** 2
            p -= lr * (m1[i] / (1 - 0.9 ** t)) / (np.sqrt(m2[i] / (1 - 0.999 ** t)) + 1e-8)
    return params, {k: np.array(v) for k, v in hist.items()}


print("=== 平衡训练（beta=1）===")
params_bal, h_bal = train(1.0, seed=5383)
k0, i0, m0, s0 = aggregate_stats(*params_bal)
# 同一轮训练在第 300 步（索引 6）的快照
k_mid = h_bal["kl_agg"][6]
i_mid = h_bal["mutual"][6]
m_mid = h_bal["mse"][6]
s_mid = h_bal["std"][6]
print("初始：KL_agg=%.4f，I=%.4f，MSE=%.4f，后验标准差=%.4f"
      % (h_bal["kl_agg"][0], h_bal["mutual"][0], h_bal["mse"][0], h_bal["std"][0]))
print("300 步：KL_agg=%.4f，I=%.4f，MSE=%.4f，后验标准差=%.4f"
      % (k_mid, i_mid, m_mid, s_mid))
print("4000 步：KL_agg=%.4f，I=%.4f，MSE=%.4f，后验标准差=%.4f"
      % (k0, i0, m0, s0))
print("KL_agg 下降 %.1f%%，I 从 %.4f 升到 %.4f"
      % (100 * (1 - k0 / h_bal["kl_agg"][0]), h_bal["mutual"][0], i0))

print("\n=== 坍缩训练（beta=20）===")
params_col, h_col = train(20.0, seed=5383)
k1, i1, m1v, s1 = aggregate_stats(*params_col)
print("4000 步：KL_agg=%.4f，I=%.4f，MSE=%.4f，后验标准差=%.4f"
      % (k1, i1, m1v, s1))
print("互信息之比 I(bal)/I(col) = %.1f" % (i0 / max(i1, 1e-12)))
print("数据每维方差（坍缩时的 MSE 上限）= %.4f" % (np.trace(np.cov(X, rowvar=False)) / D))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
ax.plot(h_bal["step"], h_bal["kl_agg"], lw=2, color="#4C72B0", label=r"$\beta=1$")
ax.plot(h_col["step"], h_col["kl_agg"], lw=2, color="#C44E52", label=r"$\beta=20$")
ax.set_yscale("log")
ax.set_xlabel("迭代步")
ax.set_ylabel(r"$\mathrm{KL}(q(z)\|N(0,I))$")
ax.set_title("聚合后验被 KL 项拉向先验")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: "%g" % v))

ax = axes[1]
ax.plot(h_bal["step"], h_bal["mutual"], lw=2, color="#55A868", label=r"$I(x;z)$")
ax.set_xlabel("迭代步")
ax.set_ylabel("互信息（nats）", color="#55A868")
ax.tick_params(axis="y", colors="#55A868")
ax2 = ax.twinx()
ax2.plot(h_bal["step"], h_bal["mse"], lw=2, ls="--", color="#8172B3",
         label="重构 MSE")
ax2.set_ylabel("每维重构 MSE", color="#8172B3")
ax2.tick_params(axis="y", colors="#8172B3")
ax.set_title(r"$\beta=1$：互信息上升、重构下降")
ax.grid(alpha=0.3)

ax = axes[2]
mu = X @ params_bal[0] + params_bal[1]
ax.scatter(mu[::4, 0], mu[::4, 1], s=6, alpha=0.35, color="#4C72B0",
           label=r"聚合后验样本 $\mu(x)$")
th = np.linspace(0, 2 * np.pi, 300)
for r, c in ((1.0, "black"), (2.0, "gray")):
    ax.plot(r * np.cos(th), r * np.sin(th), ls="--", lw=1.2, color=c)
ax.set_aspect("equal")
ax.set_xlim(-3.5, 3.5)
ax.set_ylim(-3.5, 3.5)
ax.set_xlabel("z1")
ax.set_ylabel("z2")
ax.set_title("聚合后验 vs 先验（虚线圆）")
ax.text(-3.3, 2.7, "样本散布 + 逐样本方差\n≈ $N(0,I)$", fontsize=8)
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_10_vae_why.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_05_10_vae_why.png")
