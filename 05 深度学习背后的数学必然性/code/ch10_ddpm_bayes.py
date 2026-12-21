# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（三）：DDPM = 贝叶斯 + 去噪
参考：https://spaces.ac.cn/archives/9164
  - 用贝叶斯 p(x_{t-1}|x_t,x0) = p(x_t|x_{t-1})p(x_{t-1}|x0)/p(x_t|x0) 得到后验；
  - 结果是正态分布，均值/协方差有闭式；再用 x̂0 替代 x0 得到 p(x_{t-1}|x_t)；
  - 两种特例（单点数据、标准正态数据）给出两个常用的采样方差。
运行：python ch10_ddpm_bayes.py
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

rng = np.random.default_rng(11)
T = 1000
idx = np.arange(T + 1)
abar = np.cos(0.5 * np.pi * idx / T) ** 2
bbar = np.sqrt(1 - abar ** 2)
t = 500
a_t = abar[t] / abar[t - 1]
b_t = np.sqrt(1 - a_t ** 2)
a1, b1, b0 = abar[t - 1], bbar[t - 1], bbar[t]
x0, xt = 0.7, 1.3
grid = np.linspace(-8, 8, 40001)
dx = grid[1] - grid[0]


def trapz(y):
    return np.sum(0.5 * (y[1:] + y[:-1])) * dx


def posterior(mu_prior, var_prior):
    """给定 x_{t-1} ~ N(mu_prior,var_prior) 与 x_t，贝叶斯后验的均值/方差。"""
    lik = np.exp(-0.5 * (xt - a_t * grid) ** 2 / b_t ** 2)
    pri = np.exp(-0.5 * (grid - mu_prior) ** 2 / var_prior)
    p = lik * pri
    p /= trapz(p)
    m = trapz(p * grid)
    v = trapz(p * (grid - m) ** 2)
    return m, v


# 1) 一般情形：p(x_{t-1}|x0) = N(abar_{t-1} x0, bbar_{t-1}^2)
m_num, v_num = posterior(a1 * x0, b1 ** 2)
m_th = a_t * b1 ** 2 / b0 ** 2 * xt + a1 * b_t ** 2 / b0 ** 2 * x0
v_th = b1 ** 2 * b_t ** 2 / b0 ** 2
print('后验均值：数值 %.8f，公式 %.8f，相对偏差 %.2e'
      % (m_num, m_th, abs(m_num - m_th) / abs(m_th)))
print('后验方差：数值 %.8f，公式 %.8f，相对偏差 %.2e'
      % (v_num, v_th, abs(v_num - v_th) / v_th))

# 2) 单点数据 x0=0：p(x_{t-1}|x_t)=N(·, bbar_{t-1}^2 b_t^2 / bbar_t^2)
m_num, v_num = posterior(0.0, b1 ** 2)
print('单点数据：数值方差 %.8f，理论 %.8f' % (v_num, v_th))

# 3) 数据为标准正态：p(x_{t-1}|x_t)=N(a_t x_t, b_t^2)
m_num, v_num = posterior(0.0, 1.0)                # p(x_{t-1}) = N(0,1)
print('标准正态数据：数值方差 %.8f，理论 b_t^2=%.8f' % (v_num, b_t ** 2))
print('两种常用采样方差：bbar_{t-1}^2 b_t^2/bbar_t^2=%.6f，b_t^2=%.6f'
      % (v_th, b_t ** 2))

# 4) 用 x̂0 替换后的 DDPM 均值恒等式
eps = rng.normal(size=200000)
xhat = (xt - b0 * eps) / abar[t]
mean_form = a_t * b1 ** 2 / b0 ** 2 * xt + a1 * b_t ** 2 / b0 ** 2 * xhat
ddpm_form = (xt - b_t ** 2 / b0 * eps) / a_t
print('DDPM 均值两种写法最大差异: %.2e' % np.max(np.abs(mean_form - ddpm_form)))

# 5) KL：真实后验 vs 用完美均值近似
m_num, v_num = posterior(a1 * x0, b1 ** 2)
kl = 0.5 * (np.log(v_th / v_num) + v_num / v_th - 1 + (m_num - m_th) ** 2 / v_th)
print('后验用正确均值/方差时的 KL: %.2e' % abs(kl))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(grid, np.exp(-0.5 * (grid - m_th) ** 2 / v_th) / np.sqrt(2 * np.pi * v_th))
axes[0].set_xlim(-2, 3); axes[0].set_xlabel('$x_{t-1}$')
axes[0].set_ylabel('后验密度'); axes[0].set_title('(a) $p(x_{t-1}|x_t,x_0)$')
axes[0].grid(alpha=0.3)
vv = []
for tt in range(1, T + 1):
    aa = abar[tt] / abar[tt - 1]
    bb = np.sqrt(1 - aa ** 2)
    vv.append(bbar[tt - 1] ** 2 * bb ** 2 / bbar[tt] ** 2)
axes[1].plot(np.arange(1, T + 1), vv, label=r'$\bar\beta_{t-1}^2\beta_t^2/\bar\beta_t^2$')
axes[1].plot(np.arange(1, T + 1), 1 - (abar[1:] / abar[:-1]) ** 2, '--', label=r'$\beta_t^2$')
axes[1].set_xlabel('t'); axes[1].set_ylabel('采样方差')
axes[1].set_title('(b) 两种常用方差')
axes[1].legend(fontsize=8); axes[1].set_yscale('log')
plt.tight_layout()
plt.savefig('fig_05_10_ddpm_bayes.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_ddpm_bayes.png')
