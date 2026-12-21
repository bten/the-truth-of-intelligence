# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（四）：DDIM = 高观点DDPM
参考：https://spaces.ac.cn/archives/9181
  - 丢掉 p(x_t|x_{t-1})，只用边缘 p(x_t|x0) 与待定系数求 p(x_{t-1}|x_t,x0)；
  - 解出含自由方差 σ_t 的一族解，σ=0 即确定性 DDIM，σ=DDPM 值还原 DDPM；
  - 训练结果包含任意子序列，于是可以跳步加速。
运行：python ch10_ddim.py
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

rng = np.random.default_rng(10)
T = 1000
idx = np.arange(T + 1)
abar = np.cos(0.5 * np.pi * idx / T) ** 2
bbar = np.sqrt(1 - abar ** 2)
t = 500
a1, b1 = abar[t - 1], bbar[t - 1]
a0, b0 = abar[t], bbar[t]
bt = np.sqrt(1 - (a0 / a1) ** 2)

# 1) 待定系数恒等式
print('=== κ、λ 的矩条件（t=%d）===' % t)
sigs = np.linspace(0, b1 * 0.999, 6)
e1, e2 = [], []
for s in sigs:
    kap = np.sqrt(b1 ** 2 - s ** 2) / b0
    lam = a1 - a0 * kap
    e1.append(abs(kap * a0 + lam - a1))
    e2.append(abs(kap ** 2 * b0 ** 2 + s ** 2 - b1 ** 2))
print('  均值条件最大残差 %.2e，方差条件最大残差 %.2e' % (max(e1), max(e2)))

# 2) 蒙特卡洛：边缘分布与 σ 无关
n = 200000
x0 = rng.normal(size=n)
xt = a0 * x0 + b0 * rng.normal(size=n)
mc = []
for s in sigs:
    kap = np.sqrt(b1 ** 2 - s ** 2) / b0
    lam = a1 - a0 * kap
    xp = kap * xt + lam * x0 + s * rng.normal(size=n)
    resid = xp - a1 * x0
    mc.append(max(abs(np.mean(resid)), abs(np.std(resid) - b1)) / b1)
print('  边缘矩最大相对误差: %.2e' % max(mc))

# 3) σ 取 DDPM 值时，均值公式与 DDPM 完全相同
eps = rng.normal(size=n)
s_ddpm = b1 * bt / b0
kap = np.sqrt(b1 ** 2 - s_ddpm ** 2) / b0
lam = a1 - a0 * kap
alpha = a0 / a1
mean_ddim = (xt - (b0 - alpha * np.sqrt(b1 ** 2 - s_ddpm ** 2)) * eps) / alpha
mean_ddpm = (xt - bt ** 2 / b0 * eps) / alpha
print('  σ=DDPM 时 DDIM 均值与 DDPM 的最大差异: %.2e'
      % np.max(np.abs(mean_ddim - mean_ddpm)))

# 4) 子序列加速：完整 1000 步与 50、10 步
print('=== 子序列采样（p0=N(0,1)，解析去噪器）===')


def post_mean(xt, tt):
    v = bbar[tt] ** 2 + abar[tt] ** 2
    return abar[tt] * xt / v


def sample(nstep):
    grid = np.linspace(T, 0, nstep + 1).astype(int)
    x = rng.normal(size=40000)
    for i in range(nstep):
        tt, tp = grid[i], grid[i + 1]
        xhat = post_mean(x, tt)
        x = abar[tp] * xhat + bbar[tp] * (x - abar[tt] * xhat) / bbar[tt]
    return x


for ns in (1000, 50, 10):
    xs = sample(ns)
    print('  步数 %4d：均值 %.4f，标准差 %.4f（理论 1）' % (ns, xs.mean(), xs.std()))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(sigs, mc, 'o-')
axes[0].set_xlabel(r'$\sigma_t$'); axes[0].set_ylabel('边缘矩相对误差')
axes[0].set_title('(a) 任意 σ 都保持边缘分布')
axes[0].grid(alpha=0.3)
axes[1].plot([1000, 50, 10], [sample(s).std() for s in (1000, 50, 10)], 's-')
axes[1].axhline(1.0, color='gray', ls='--')
axes[1].set_xlabel('采样步数'); axes[1].set_ylabel('生成标准差')
axes[1].set_title('(b) 跳步加速')
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_ddim.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_ddim.png')
