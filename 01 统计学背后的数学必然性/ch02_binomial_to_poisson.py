# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：从二项分布到泊松分布——母函数的优雅证明
复现科学空间《当概率遇上复变：从二项分布到泊松分布》(archives/3188)：
二项母函数 (q+px)^n = (1 + λ(x-1)/n)^n --n→∞--> e^{λ(x-1)}（泊松母函数）。
验证：展开系数恰为 e^{-λ}λ^k/k!；且数值上二项 pmf 收敛到泊松 pmf。
"""
import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

lam = 6.0  # 保持 np=λ 不变
print("=" * 60)
print("母函数极限：(1 + λ(x-1)/n)^n → e^{λ(x-1)}，λ=%.1f" % lam)
for n in [10, 100, 1000, 10000]:
    x = 1.5
    lhs = (1 + lam*(x-1)/n)**n
    rhs = math.exp(lam*(x-1))
    print("  n=%5d  (1+λ(x-1)/n)^n=%.8f  e^{λ(x-1)}=%.8f  差=%.2e" % (n, lhs, rhs, abs(lhs-rhs)))

# 验证系数：e^{-λ} e^{λx} = Σ e^{-λ} λ^k/k! x^k
print("=" * 60)
print("泊松 pmf P(X=k)=e^{-λ}λ^k/k!，归一化和 = %.10f" % sum(math.exp(-lam)*lam**k/math.factorial(k) for k in range(60)))

# 二项 → 泊松：pmf 逐点收敛
ks = np.arange(0, 16)
poisson = np.array([math.exp(-lam)*lam**k/math.factorial(k) for k in ks])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for n in [20, 100, 1000]:
    p = lam/n
    binom = np.array([math.comb(n, int(k))*p**k*(1-p)**(n-k) for k in ks])
    axes[0].plot(ks, binom, 'o-', ms=3, label='二项 n=%d' % n)
axes[0].plot(ks, poisson, 'k--', lw=2, label='泊松 λ=6')
axes[0].legend(); axes[0].set_title('二项 pmf → 泊松 pmf')
# 母函数曲线收敛
xv = np.linspace(0, 2, 200)
for n in [10, 50, 500]:
    axes[1].plot(xv, (1+lam*(xv-1)/n)**n, label='n=%d' % n)
axes[1].plot(xv, np.exp(lam*(xv-1)), 'k--', lw=2, label=r'$e^{\lambda(x-1)}$')
axes[1].legend(); axes[1].set_title('母函数收敛')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_binomial_to_poisson.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
