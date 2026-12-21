# -*- coding: utf-8 -*-
"""
从重参数的角度看离散概率分布的构建
  p_i = P[argmax_j (mu_j + eps_j) = i]
      = ∫ p(eps_i) * prod_{j != i} Phi(mu_i - mu_j + eps_i) d eps_i
  其中 Phi、p 是噪声 eps 的累积分布函数与密度。
  - eps ~ Gumbel 时该积分给出 Softmax；
  - 一般噪声（如标准正态）没有解析解，只能用 t = Phi(eps) 换元后数值积分。
  该构造自动满足：p_i >= 0、sum p_i = 1、保序、平移不变。

参考：苏剑林《从重参数的角度看离散概率分布的构建》
      https://spaces.ac.cn/archives/9085

运行：python ch04_reparameterized_discrete.py
"""

import numpy as np
from scipy.special import erf
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(9085)


def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def probs_numeric(mu, cdf, ppf, K=40001):
    """
    用中点求积计算 p_i = ∫_0^1 prod_{j!=i} Phi(mu_i - mu_j + Phi^{-1}(t)) dt。
    只需要 cdf 与分位函数 ppf，不需要密度。
    """
    mu = np.asarray(mu, dtype=float)
    n = mu.size
    t = np.arange(1, K + 1) / (K + 1.0)
    eps = ppf(t)
    p = np.empty(n)
    for i in range(n):
        prod = np.ones(K)
        for j in range(n):
            if j != i:
                prod *= cdf(mu[i] - mu[j] + eps)
        p[i] = prod.mean()
    return p


gumbel_cdf = lambda x: np.exp(-np.exp(-x))
gumbel_ppf = lambda t: -np.log(-np.log(t))
normal_cdf = lambda x: 0.5 * (1.0 + erf(x / np.sqrt(2.0)))
normal_ppf = norm.ppf

mu = np.array([0.6, -0.8, 1.4, 0.0])

# 1) Gumbel 噪声：数值积分应给出 Softmax
p_softmax = softmax(mu)
p_gumbel = probs_numeric(mu, gumbel_cdf, gumbel_ppf, K=40001)
print("mu =", np.round(mu, 3))
print("Softmax          :", np.round(p_softmax, 8))
print("Gumbel 数值积分  :", np.round(p_gumbel, 8))
print("两者最大偏差     : %.2e" % np.abs(p_gumbel - p_softmax).max())

# 2) 正态噪声：数值积分 vs 蒙特卡洛
p_normal = probs_numeric(mu, normal_cdf, normal_ppf, K=40001)
N = 1000000
eps = rng.standard_normal((N, mu.size))
idx = np.argmax(mu + eps, axis=1)
p_mc = np.bincount(idx, minlength=mu.size) / N
print("\n正态噪声数值积分 :", np.round(p_normal, 6))
print("正态噪声蒙特卡洛 :", np.round(p_mc, 6))
print("最大偏差         : %.2e（蒙特卡洛标准误约 %.1e）"
      % (np.abs(p_normal - p_mc).max(), 1.0 / np.sqrt(N)))

# 3) 性质检验：平移不变、保序
shift = 3.7
p_shift = probs_numeric(mu + shift, normal_cdf, normal_ppf, K=40001)
print("\n平移 mu + %.1f 后最大偏差：%.2e" % (shift, np.abs(p_shift - p_normal).max()))
order_ok = np.all(np.diff(p_normal[np.argsort(mu)]) > 0)
print("保序性（mu 越大 p 越大）：", order_ok)

# 4) 二元特例：正态噪声给出 probit  p = Phi(Delta/sqrt(2))
delta = 1.5
mu2 = np.array([delta, 0.0])
p2 = probs_numeric(mu2, normal_cdf, normal_ppf, K=80001)
print("\n二元 Delta=%.1f：数值 %.8f，闭式 Phi(Delta/sqrt2) = %.8f"
      % (delta, p2[0], norm.cdf(delta / np.sqrt(2.0))))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

xpos = np.arange(mu.size)
w = 0.26
axes[0].bar(xpos - w, p_softmax, w, label='Softmax（Gumbel 解析解）')
axes[0].bar(xpos, p_gumbel, w, label='Gumbel 数值积分')
axes[0].bar(xpos + w, p_normal, w, label='正态噪声数值积分')
axes[0].set_xticks(xpos)
axes[0].set_xticklabels([r'$\mu_%d$' % (i + 1) for i in range(mu.size)])
axes[0].set_ylabel('概率 $p_i$')
axes[0].set_title(r'同一 $\mu$ 下三种分布构建的对比')
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, axis='y')

deltas = np.linspace(-4, 4, 241)
axes[1].plot(deltas, norm.cdf(deltas / np.sqrt(2.0)), lw=2,
             label=r'正态噪声：$\Phi(\Delta/\sqrt{2})$')
axes[1].plot(deltas, 1.0 / (1.0 + np.exp(-deltas)), '--', lw=2,
             label=r'Gumbel 噪声：$\sigma(\Delta)$')
axes[1].set_xlabel(r'$\Delta = \mu_1 - \mu_2$')
axes[1].set_ylabel('$p_1$')
axes[1].set_title('二元情形：probit 与 logistic 两条曲线')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_04_reparam_dist.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_01_04_reparam_dist.png")
