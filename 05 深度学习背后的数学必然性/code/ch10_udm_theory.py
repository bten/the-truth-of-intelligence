# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（十）：统一扩散模型（理论篇）
参考：https://spaces.ac.cn/archives/9262
  - 前向 x_t = F_t(x0,eps)；反向分解 p(x_{t-1}|x_t) = ∫p(x_{t-1}|x_t,x0)p(x0|x_t)dx0；
  - 基准选择 p(x_{t-1}|x_t,x0)=p(x_{t-1}|x0)（忽略 x_t），改进选择用 eps 的可逆性；
  - 对线性高斯前向，待定系数法给出含自由方差 σ_t 的一族解：κ,λ,σ。
运行：python ch10_udm_theory.py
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

rng = np.random.default_rng(5)
T = 200
idx = np.arange(T + 1)
abar = np.cos(0.5 * np.pi * idx / T) ** 2
bbar = np.sqrt(1 - abar ** 2)
t = 120
a1, b1 = abar[t - 1], bbar[t - 1]
a0, b0 = abar[t], bbar[t]
bt = np.sqrt(1 - (a0 / a1) ** 2)          # 单步 beta_t
print('t=%d：abar_t=%.6f bbar_t=%.6f abar_{t-1}=%.6f bbar_{t-1}=%.6f'
      % (t, a0, b0, a1, b1))

# 1) 待定系数：κ abar_t + λ = abar_{t-1}，κ^2 bbar_t^2 + σ^2 = bbar_{t-1}^2
sig_grid = np.linspace(0, b1 * 0.999, 7)
err_mean, err_var = [], []
for s in sig_grid:
    kap = np.sqrt(b1 ** 2 - s ** 2) / b0
    lam = a1 - a0 * kap
    err_mean.append(abs(kap * a0 + lam - a1))
    err_var.append(abs(kap ** 2 * b0 ** 2 + s ** 2 - b1 ** 2))
print('矩条件最大残差：均值 %.2e，方差 %.2e' % (max(err_mean), max(err_var)))

# 2) 蒙特卡洛：任意 σ 都还原 p(x_{t-1}|x0)
n = 200000
x0 = rng.normal(size=n)
xt = a0 * x0 + b0 * rng.normal(size=n)
mc_err = []
for s in sig_grid:
    kap = np.sqrt(b1 ** 2 - s ** 2) / b0
    lam = a1 - a0 * kap
    xp = kap * xt + lam * x0 + s * rng.normal(size=n)
    resid = xp - a1 * x0                       # 条件分布 p(x_{t-1}|x0)
    mc_err.append(max(abs(resid.mean()), abs(resid.std() - b1) / b1))
print('蒙特卡洛矩匹配最大相对误差: %.2e' % max(mc_err))

# 3) 三个常见参数点
print('=== 自由方差 σ_t 的三个选择（t=%d）===' % t)
choices = {'DDPM': b1 * bt / b0, 'DDIM': 0.0, 'beta_t': bt}
for name, s in choices.items():
    kap = np.sqrt(b1 ** 2 - s ** 2) / b0
    lam = a1 - a0 * kap
    print('  %-7s σ=%.6f κ=%.6f λ=%.6f' % (name, s, kap, lam))

# 4) 每步位移：基准选择 vs 确定性（σ=0）
kap0 = np.sqrt(b1 ** 2 - 0.0) / b0
lam0 = a1 - a0 * kap0
x_simple = a1 * x0 + b1 * rng.normal(size=n)          # 重新抽 eps
x_det = kap0 * xt + lam0 * x0
print('每步平均位移 |x_{t-1}-x_t|：基准选择=%.4f，确定性 σ=0=%.4f，比值=%.2f'
      % (np.mean(np.abs(x_simple - xt)), np.mean(np.abs(x_det - xt)),
         np.mean(np.abs(x_simple - xt)) / np.mean(np.abs(x_det - xt))))

# 5) σ 的上界：超过 bbar_{t-1} 时根号内的量变负
print('σ 上界 bbar_{t-1}=%.6f；取 1.2 倍时 bbar^2-σ^2=%.4f（不可行）'
      % (b1, b1 ** 2 - (1.2 * b1) ** 2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(idx, abar, label=r'$\bar\alpha_t$')
axes[0].plot(idx, bbar, label=r'$\bar\beta_t$')
axes[0].axvline(t, color='gray', ls=':')
axes[0].set_xlabel('t'); axes[0].set_title('(a) 余弦噪声表')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
axes[1].plot(sig_grid, mc_err, 'o-')
axes[1].set_xlabel(r'$\sigma_t$'); axes[1].set_ylabel('矩匹配相对误差')
axes[1].set_title('(b) 任意 σ 都满足边缘分布恒等式')
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_udm_theory.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_udm_theory.png')
