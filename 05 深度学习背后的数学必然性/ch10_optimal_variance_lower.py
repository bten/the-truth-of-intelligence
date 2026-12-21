# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（八）：最优扩散方差估计（下）
参考：https://spaces.ac.cn/archives/9246
  - Analytic-DPM 的方差估计 σ̄_t^2 = bbar^2/abar^2 (1 - E||eps_θ||^2/d)；
  - 均值不完美时应改用最大似然 σ^2 = E||x0-μ̂(x_t)||^2/d；
  - 完美均值时两者一致，均值有偏时 MLE 更优（负对数似然更低）。
运行：python ch10_optimal_variance_lower.py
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

rng = np.random.default_rng(7)
T = 200
idx = np.arange(T + 1)
abar = np.cos(0.5 * np.pi * idx / T) ** 2
bbar = np.sqrt(1 - abar ** 2)
MU = np.array([-2.0, 2.0])
SD = 0.3
t = 100
a, b = abar[t], bbar[t]

n = 400000
comp = rng.integers(2, size=n)
x0 = MU[comp] + SD * rng.normal(size=n)
xt = a * x0 + b * rng.normal(size=n)

# 精确后验均值 E[x0|x_t]
v = b ** 2 + a ** 2 * SD ** 2
lp = -0.5 * (xt - a * MU[:, None]) ** 2 / v
lp = lp - lp.max(axis=0)
w = np.exp(lp)
w /= w.sum(axis=0)
mu_i = MU[:, None] + (a * SD ** 2 / v) * (xt[None, :] - a * MU[:, None])
mu_true = w[0] * mu_i[0] + w[1] * mu_i[1]

# 1) Analytic-DPM 估计
eps_theta = (xt - a * mu_true) / b
sig_analytic = b ** 2 / a ** 2 * (1 - np.mean(eps_theta ** 2))
# 2) 完美均值下的真实条件方差
sig_true = np.mean((x0 - mu_true) ** 2)
print('t=%d：abar=%.4f bbar=%.4f' % (t, a, b))
print('Analytic-DPM 估计 %.4f，真实条件方差 %.4f，相对偏差 %.2e'
      % (sig_analytic, sig_true, abs(sig_analytic - sig_true) / sig_true))

# 3) 均值有偏时的 MLE
BIAS = 0.3
mu_hat = mu_true + BIAS
sig_mle = np.mean((x0 - mu_hat) ** 2)
print('不完美均值 μ̂=μ+%.1f：MLE 方差 %.4f（= %.4f + %.4f）'
      % (BIAS, sig_mle, sig_true, BIAS ** 2))

# 4) 负对数似然比较（新样本）
x0n = MU[rng.integers(2, size=200000)] + SD * rng.normal(size=200000)
xtn = a * x0n + b * rng.normal(size=200000)
v2 = b ** 2 + a ** 2 * SD ** 2
lpn = -0.5 * (xtn - a * MU[:, None]) ** 2 / v2
lpn = lpn - lpn.max(axis=0)
wn = np.exp(lpn)
wn /= wn.sum(axis=0)
mu_in = MU[:, None] + (a * SD ** 2 / v2) * (xtn[None, :] - a * MU[:, None])
mun = wn[0] * mu_in[0] + wn[1] * mu_in[1] + BIAS

def nll(s):
    return np.mean(0.5 * np.log(2 * np.pi * s) + 0.5 * (x0n - mun) ** 2 / s)


print('=== 固定不完美均值 μ̂ 时的负对数似然 ===')
print('  σ^2=Analytic-DPM %.4f -> NLL %.4f' % (sig_analytic, nll(sig_analytic)))
print('  σ^2=sig_true     %.4f -> NLL %.4f' % (sig_true, nll(sig_true)))
print('  σ^2=MLE          %.4f -> NLL %.4f' % (sig_mle, nll(sig_mle)))

# 5) 对角 vs 标量：4 维各向异性数据
d = 4
A = np.array([0.2, 0.3, 0.5, 0.8])
m0 = np.array([-1.0, 0.0, 1.0, 2.0])
X0 = m0 + A * rng.normal(size=(n, d))
Xt = a * X0 + b * rng.normal(size=(n, d))
mu_d = (a * A ** 2) / (b ** 2 + a ** 2 * A ** 2) * Xt \
    + b ** 2 / (b ** 2 + a ** 2 * A ** 2) * m0
resid = (X0 - mu_d) ** 2
print('各维条件方差: %s' % np.round(resid.mean(axis=0), 4))
print('标量近似（各维取平均）: %.4f' % resid.mean())
print('标量近似的最大相对偏差: %.2e'
      % np.max(np.abs(resid.mean(axis=0) - resid.mean()) / resid.mean(axis=0)))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].hist(x0, bins=80, density=True, alpha=0.5, label='$x_0$')
axes[0].set_xlim(-4, 4); axes[0].legend(fontsize=8)
axes[0].set_title('(a) 双峰数据 p0')
axes[1].bar(range(d), resid.mean(axis=0), color='steelblue', alpha=0.8, label='各维方差')
axes[1].axhline(resid.mean(), color='crimson', ls='--', label='标量平均')
axes[1].set_xlabel('维度'); axes[1].set_ylabel('条件方差')
axes[1].set_title('(b) 各向异性：标量近似误差')
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig('fig_05_10_optimal_variance_lower.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_optimal_variance_lower.png')
