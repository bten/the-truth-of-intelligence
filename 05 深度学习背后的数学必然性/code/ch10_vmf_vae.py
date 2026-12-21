# -*- coding: utf-8 -*-
"""
变分自编码器（七）：球面上的VAE（vMF-VAE）
参考：https://spaces.ac.cn/archives/8404
  - 先验取球面均匀分布，后验取 von Mises-Fisher：p(z|x)=C_d(κ)exp(κ<μ(x),z>)；
  - KL(p(z|x)||uniform) = κ A_d(κ) - log C... 只依赖 d 与 κ，与 μ(x) 无关；
  - 因此 KL 有一个与编码器无关的正下界，不会消失；重参数化 x=wμ+sqrt(1-w^2)ν。
运行：python ch10_vmf_vae.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.special import iv

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(8404)
d = 2                                  # d=2：球面 S^1，便于可视化


def sample_vmf(mu, kappa, n):
    """按原文的逆累积分布方法从 vMF 采样。"""
    if kappa == 0:
        z = rng.normal(size=(n, d))
        return z / np.linalg.norm(z, axis=1, keepdims=True)
    eps = 1e-7
    grid = np.arange(-1 + eps, 1, eps)
    logp = kappa * grid + 0.5 * (d - 3) * np.log(1 - grid ** 2)
    cdf = np.cumsum(np.exp(logp - logp.max()))
    cdf /= cdf[-1]
    w = np.interp(rng.random(n), cdf, grid)
    if d == 2:
        nu = np.array([-mu[1], mu[0]]) * rng.choice([-1.0, 1.0], size=(n, 1))
    else:
        e = rng.normal(size=(n, d))
        e -= np.outer(e @ mu, mu)
        nu = e / np.linalg.norm(e, axis=1, keepdims=True)
    return w[:, None] * mu[None, :] + np.sqrt(1 - w ** 2)[:, None] * nu


mu = np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)])
A_theory = lambda k: iv(1, k) / iv(0, k)          # d=2 时 E[<mu,z>]
KL = lambda k: k * A_theory(k) - np.log(iv(0, k))  # κA - log I_0(κ)

print('κ=2：样本平均余弦 %.6f，理论 I1/I0 = %.6f'
      % (np.mean(sample_vmf(mu, 2.0, 400000) @ mu), A_theory(2.0)))
z2 = sample_vmf(mu, 2.0, 400000)
kl_mc = np.mean(2.0 * (z2 @ mu) - np.log(iv(0, 2.0)))
print('κ=2：KL 数值 %.6f，解析 κA-logI0 = %.6f' % (kl_mc, KL(2.0)))

angles = rng.uniform(0, 2 * np.pi, 20)
kls = []
for a in angles:
    m = np.array([np.cos(a), np.sin(a)])
    zz = sample_vmf(m, 2.0, 50000)
    kls.append(np.mean(2.0 * (zz @ m) - np.log(iv(0, 2.0))))
print('随机换 20 个 μ(x)：KL 均值 %.4f，标准差 %.2e（与方向无关）'
      % (np.mean(kls), np.std(kls)))
print('对照高斯 VAE：μ=0,σ=1 时 KL=0（可消失）；vMF κ=2 时 KL=%.4f' % KL(2.0))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
bins = np.linspace(-np.pi, np.pi, 61)
colors = {0.5: 'tab:gray', 2.0: 'tab:orange', 8.0: 'tab:blue'}
for k, c in colors.items():
    zz = sample_vmf(mu, k, 20000)
    delta = np.arctan2(zz[:, 1], zz[:, 0]) - np.arctan2(mu[1], mu[0])
    delta = (delta + np.pi) % (2 * np.pi) - np.pi
    axes[0].hist(delta, bins=bins, histtype='step', lw=1.8, density=True,
                 color=c, label=r'$\kappa=%.1f$' % k)
axes[0].set_xlabel(r'与 $\mu$ 的夹角')
axes[0].set_ylabel('角密度')
axes[0].set_title('(a) 球面 vMF 采样：κ 越大越集中')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

ks = np.linspace(0.01, 12, 200)
axes[1].plot(ks, [KL(k) for k in ks], label=r'$KL= \kappa A_d(\kappa)-\log I_0(\kappa)$')
axes[1].axhline(0, color='k', ls='--', lw=1, label='下界 0')
axes[1].scatter([2.0], [KL(2.0)], color='tab:red', zorder=5)
axes[1].annotate(r'$\kappa=2$: %.3f' % KL(2.0), (2.0, KL(2.0)),
                 textcoords='offset points', xytext=(8, 8), fontsize=8)
axes[1].set_xlabel(r'凝聚度 $\kappa$'); axes[1].set_ylabel('KL')
axes[1].set_title('(b) KL 有与编码器无关的正下界')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_vmf_vae.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_vmf_vae.png')
