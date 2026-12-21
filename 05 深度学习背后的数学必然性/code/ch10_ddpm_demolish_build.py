# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（一）：DDPM = 拆楼 + 建楼
参考：https://spaces.ac.cn/archives/9119
  - 单步 x_t = a_t x_{t-1} + b_t eps_t，a_t^2 + b_t^2 = 1；
  - 叠加性给出 x_t = abar_t x0 + bbar_t eps，且 abar_t^2 + bbar_t^2 = 1；
  - 把 (eps_{t-1}, eps_t) 合成一个噪声，即可把四随机变量的损失降成三随机变量；
  - 该换元是恒等式：并不是另一种模型，只是把一重积分解析算掉。
运行：python ch10_ddpm_demolish_build.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(9119)
T = 1000
idx = np.arange(T + 1)
# 原文的噪声表：alpha_t = sqrt(1 - 0.02 t / T)
alpha = np.ones(T + 1)
alpha[1:] = np.sqrt(1 - 0.02 * np.arange(1, T + 1) / T)
abar = np.cumprod(alpha)
bbar = np.sqrt(1 - abar ** 2)

# 1) “拆楼”的方差递推：v_t = alpha_t^2 v_{t-1} + beta_t^2，应恒等于 1 - abar_t^2
v = np.zeros(T + 1)
for t in range(1, T + 1):
    v[t] = alpha[t] ** 2 * v[t - 1] + (1 - alpha[t] ** 2)
print('叠加性检验：max|v_t-(1-abar_t^2)| = %.2e' % np.max(np.abs(v - (1 - abar ** 2))))
print('噪声表端点：abar_T = %.6f（原文估计 e^{-5}=%.6f）' % (abar[T], np.exp(-5)))

# 2) “降低方差”恒等式（t=500）
t = 500
a_t = abar[t] / abar[t - 1]
b_t = np.sqrt(1 - a_t ** 2)
b1, b0 = bbar[t - 1], bbar[t]
x0 = 0.7
# 用二维 Gauss-Hermite 积分代替采样，避免 Monte Carlo 噪声掩盖恒等式
nodes, weights = np.polynomial.hermite.hermgauss(120)
nodes = np.sqrt(2) * nodes
weights = weights / np.sqrt(np.pi)
XI, OM = np.meshgrid(nodes, nodes, indexing='ij')
WT = np.outer(weights, weights)
# 由 x_t = abar_t x0 + bbar_t eps 与 x_t = a_t x_{t-1} + b_t eps_t 反解 eps_t
eps_t = (b_t * XI - a_t * b1 * OM) / b0
x_t = abar[t] * x0 + b0 * XI
f = np.tanh(x_t)                      # 任意只依赖 x_t 的预测器 epsilon_theta
lhs = np.sum(WT * (eps_t - f) ** 2)
rhs = (b_t ** 2 / b0 ** 2) * np.sum(WT * (XI - (b0 / b_t) * f) ** 2) + a_t ** 2 * b1 ** 2 / b0 ** 2
print('降方差恒等式：LHS=%.10f，RHS=%.10f，残差=%.2e' % (lhs, rhs, abs(lhs - rhs)))

# 3) 最优去噪器（数据为标准正态 x0~N(0,s0^2)）的均方误差 ᾱ²s0²/(ᾱ²s0²+β̄²)
s0 = 1.0
opt_mse = abar ** 2 * s0 ** 2 / (abar ** 2 * s0 ** 2 + bbar ** 2)
mc, mc_t = [], []
for tt in range(1, T + 1, 100):
    e = rng.normal(size=200000)
    x0s = rng.normal(scale=s0, size=200000)
    xt = abar[tt] * x0s + bbar[tt] * e
    xhat0 = (abar[tt] * s0 ** 2 / (abar[tt] ** 2 * s0 ** 2 + bbar[tt] ** 2)) * xt
    eps_hat = (xt - abar[tt] * xhat0) / bbar[tt]
    mc.append(np.mean((e - eps_hat) ** 2))
    mc_t.append(tt)
mc = np.array(mc)
print('最优去噪 MSE（t=201）：Monte Carlo %.6f，解析 %.6f'
      % (mc[2], opt_mse[201]))
print('采样权重 beta_t^2/bbar_t^2（t=500）= %.6f' % (b_t ** 2 / b0 ** 2))

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
tt = np.arange(T + 1)
axes[0].plot(tt, abar, label=r'$\bar\alpha_t$')
axes[0].plot(tt, bbar, label=r'$\bar\beta_t$')
axes[0].plot(tt, abar ** 2 + bbar ** 2 - 1, '--', lw=1,
             label=r'$\bar\alpha_t^2+\bar\beta_t^2-1$')
axes[0].set_xlabel('t'); axes[0].set_ylabel('系数')
axes[0].set_title('(a) 拆楼系数：恒等式残差 $<10^{-15}$')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

axes[1].plot(np.arange(1, T + 1), opt_mse[1:], label=r'解析 $\bar\alpha_t^2s_0^2/(\bar\alpha_t^2s_0^2+\bar\beta_t^2)$')
axes[1].plot(mc_t, mc, 'o', ms=4, label='Monte Carlo')
axes[1].set_xlabel('t'); axes[1].set_ylabel(r'$\mathbb{E}\|\varepsilon-\epsilon_\theta\|^2$')
axes[1].set_title('(b) 最优噪声预测误差随噪声增大趋近 1')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_ddpm_demolish_build.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_ddpm_demolish_build.png')
