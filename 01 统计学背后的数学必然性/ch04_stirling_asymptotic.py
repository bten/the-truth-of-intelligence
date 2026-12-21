# -*- coding: utf-8 -*-
"""
第4章 前沿进展配套代码：斯特灵公式、渐近级数与欧拉乘积求和
复现科学空间《斯特灵公式与渐近级数》(3731)、《伯努利级数及相关级数的总结》(3680)：
Gamma(x+1) 的拉普拉斯方法推导；渐近级数发散；zeta(2)=pi^2/6；sum 1/(n^2±w^2)。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import gamma, gammaln

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3680)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 斯特灵公式：n! ~ sqrt(2*pi*n)(n/e)^n，以及 1+1/(12n)+1/(288n^2)
ns = np.array([2, 5, 10, 20, 50, 100])
exact = np.array([gammaln(n+1) for n in ns])
st0 = ns*np.log(ns) - ns + 0.5*np.log(2*np.pi*ns)
st1 = st0 + np.log(1 + 1/(12*ns))
print("=" * 60)
print("斯特灵公式精度（log n!）：")
for i, n in enumerate(ns):
    print("  n=%3d 误差(0阶)=%.3e 误差(+1/12n)=%.3e" % (n, abs(st0[i]-exact[i]), abs(st1[i]-exact[i])))

# 2. 渐近级数发散：I(eps)=int exp(-x^2-eps x^4)dx 的各阶展开
# sqrt(pi)*(1 - 3/4 eps + 105/32 eps^2 - 3465/128 eps^3 + ...)
def I_exact(eps):
    xs = np.linspace(-8, 8, 20001)
    return np.trapezoid(np.exp(-xs**2-eps*xs**4), xs)
for eps in [0.1, 0.05, 0.01]:
    Ie = I_exact(eps)
    s2 = np.sqrt(np.pi)*(1 - 0.75*eps + 105/32*eps**2)
    print("  eps=%.3f 精确=%.6f 二阶渐近=%.6f 误差=%.3e" % (eps, Ie, s2, abs(s2-Ie)))
print("渐近级数在固定 eps 下取无穷项发散，但前几项精度很高 -> '渐近'而非'收敛'")

# 3. 欧拉乘积求伯努利级数：zeta(2)=sum 1/n^2 = pi^2/6
N = 200000
n = np.arange(1, N+1)
s = np.sum(1.0/n**2)
print("sum_{n=1}^{%d} 1/n^2 = %.10f，pi^2/6 = %.10f，误差=%.3e" % (N, s, np.pi**2/6, abs(s-np.pi**2/6)))

# 4. sum 1/(n^2+w^2) = (pi*w*coth(pi*w)-1)/(2 w^2)
for w in [0.5, 1.0, 2.0]:
    lhs = np.sum(1.0/(n**2+w**2))
    rhs = (np.pi*w/np.tanh(np.pi*w)-1)/(2*w**2)
    print("w=%.1f: sum 1/(n^2+w^2)=%.8f, 闭式=%.8f, 误差=%.3e" % (w, lhs, rhs, abs(lhs-rhs)))
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].semilogy(ns, np.abs(st0-exact), 'o-', label='0 阶')
axes[0].semilogy(ns, np.abs(st1-exact), 's-', label='+1/(12n)')
axes[0].set_title('斯特灵公式误差随 n 衰减'); axes[0].legend(); axes[0].set_xlabel('n')
partial = np.cumsum(1.0/np.arange(1, 20001)**2)
axes[1].plot(np.arange(1, 20001), partial, 'b-', lw=1)
axes[1].axhline(np.pi**2/6, color='r', ls='--', label=r'$\pi^2/6$')
axes[1].set_title(r'欧拉级数 $\sum 1/n^2\to\pi^2/6$'); axes[1].legend()
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_04_stirling_zeta.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
