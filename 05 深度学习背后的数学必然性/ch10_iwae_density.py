# -*- coding: utf-8 -*-
"""
变分自编码器（八）：估计样本概率密度
参考：https://spaces.ac.cn/archives/8791
  - q(x) = E_{z~q(z)}[q(x|z)]，直接采样在高维/窄似然下方差极大；
  - 引入重要性分布 p(z|x)，用 q(x|z)q(z)/p(z|x) 加权；
  - 采样 K 个 z 取 log 平均，即 IWAE，K 越大下界越紧（Jensen）。
运行：python ch10_iwae_density.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter
from scipy.special import logsumexp

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(8791)
D = 16             # 隐变量维度
SIG = 0.3          # 解码器标准差


def mu(z):
    return z + 0.5 * np.sin(z)


def log_norm(x, m, s):
    return -0.5 * np.log(2 * np.pi * s ** 2) - (x - m) ** 2 / (2 * s ** 2)


def invert(x):
    """解 mu(m)=x；mu 单调（导数 >= 0.5）。"""
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mu(mid) < x:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


x_test = np.full(D, 1.5)
m_post = invert(1.5)

# 1) 参考值：逐坐标一维积分后相乘（mu 逐元素作用，先验因子化）
zg = np.linspace(-8, 8, 200001)
dz = zg[1] - zg[0]
log_1d = logsumexp(log_norm(1.5, mu(zg), SIG) + log_norm(zg, 0.0, 1.0)) + np.log(dz)
log_true = D * log_1d
print('数值积分 log q(x) = %.4f（%d 维）' % (log_true, D))

# 2) 朴素 Monte Carlo（从先验采样）
R, M = 100, 20000
naive = np.empty(R)
for r in range(R):
    z = rng.normal(size=(M, D))
    loglik = np.sum(log_norm(x_test, mu(z), SIG), axis=1)
    naive[r] = np.exp(logsumexp(loglik) - np.log(M))
frac_zero = np.mean(naive == 0)
print('朴素 MC：中位数 %.3e，零估计比例 %.2f，相对标准差 %.2f，中位数/真值 %.2e'
      % (np.median(naive), frac_zero, naive.std() / naive.mean(),
         np.median(naive) / np.exp(log_true)))

# 3) 重要性采样（从 p(z|x) 采样）
S_PROP = 0.3
is_est = np.empty(R)
for r in range(R):
    z = m_post + S_PROP * rng.normal(size=(M, D))
    logw = (np.sum(log_norm(x_test, mu(z), SIG), axis=1)
            + np.sum(log_norm(z, 0.0, 1.0), axis=1)
            - np.sum(log_norm(z, m_post, S_PROP), axis=1))
    is_est[r] = np.exp(logsumexp(logw) - np.log(M))
print('重要性采样：log 估计 %.4f，相对标准差 %.4f'
      % (np.log(is_est.mean()), is_est.std() / is_est.mean()))

# 4) IWAE 下界 E log (1/K) Σ w_k
Ks = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
R2 = 4000
bounds = []
for K in Ks:
    z = m_post + S_PROP * rng.normal(size=(R2, K, D))
    logw = (np.sum(log_norm(x_test, mu(z), SIG), axis=2)
            + np.sum(log_norm(z, 0.0, 1.0), axis=2)
            - np.sum(log_norm(z, m_post, S_PROP), axis=2))
    val = logsumexp(logw, axis=1) - np.log(K)
    bounds.append(val.mean())
bounds = np.array(bounds)
print('IWAE 下界：K=1 %.4f（gap %.4f），K=1024 %.4f（gap %.4f）'
      % (bounds[0], log_true - bounds[0], bounds[-1], log_true - bounds[-1]))

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
log_naive = np.log10(np.maximum(naive, 1e-30))
axes[0].hist(log_naive, bins=40, color='tab:red', alpha=0.75)
axes[0].axvline(log_true / np.log(10), color='k', ls='--', label='真值')
axes[0].set_xlabel(r'$\log_{10}\hat q(x)$（朴素 MC）')
axes[0].set_ylabel('频数')
axes[0].set_title('(a) 朴素 MC：中位数低 %.1f 个数量级'
                  % (-np.log10(np.median(naive) / np.exp(log_true))))
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

axes[1].semilogx(Ks, bounds, 'o-', label='IWAE 下界')
axes[1].axhline(log_true, color='k', ls='--', label=r'真值 $\log q(x)$')
axes[1].set_xlabel('采样数 K')
axes[1].set_ylabel(r'$\mathbb{E}\log\left(\frac{1}{K}\sum_k w_k\right)$')
axes[1].set_title('(b) 下界随 K 单调变紧')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')
axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))
plt.tight_layout()
plt.savefig('fig_05_10_iwae_density.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_iwae_density.png')
