# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：渐近级数与 Borel 再求和、算子法求级数
复现科学空间《从Knotsevich的级数题目谈起》(archives/3229) 与
《胡闹的胜利：将算子引入级数求和》(archives/3320) 的核心：
1) 渐近级数 Σ k! x^k 收敛半径为 0，但取前 N 项在 |x| 小时给出最优截断；
2) Borel 变换 B(t)=Σ a_k t^k/k! 把发散系数除以 k! 逼其收敛，再 Laplace 积分还原；
3) 算子法：lim_{n→∞}(1+A/n)^n = e^A，作用于 A_k=k!/2^k 得到 Σ(1/2)^k=2。
"""
import os
import math
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3229)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 渐近级数最优截断：f(x)=∫_0^∞ e^{-t}/(1+x t) dt，其渐近展开 Σ (-x)^k k!
def f_exact(x):
    return quad(lambda t: np.exp(-t)/(1+x*t), 0, np.inf)[0]

x = 0.05
print("=" * 60)
print("渐近级数 Σ(-x)^k k!，x=%.3f，真值 f(x)=%.8f" % (x, f_exact(x)))
partial = 0.0
errs = []
for k in range(15):
    partial += (-x)**k*math.factorial(k)
    errs.append(abs(partial-f_exact(x)))
    print("  取到第 %2d 项：部分和=%.8f  误差=%.2e" % (k, partial, errs[-1]))
print("  最优截断项数 = %d（误差最小），此后发散" % (int(np.argmin(errs))))

# 2. Borel 再求和：Σ k! x^k 发散；Borel 变换后 Σ x^k 收敛，积分还原
# 取 f(x)=∫_0^∞ e^{-t}/(1-xt)dt（形式），Borel: B(t)=Σ (a_k/k!) t^k，a_k=k! => B(t)=1/(1-t)
# 还原 ∫_0^∞ e^{-t} B(xt) dt = ∫_0^∞ e^{-t}/(1-xt) dt（x>0 需主值，这里用 x<0 演示）
xneg = -0.1
borel_val = quad(lambda t: np.exp(-t)/(1 - xneg*t), 0, np.inf)[0]
print("=" * 60)
print("Borel 再求和（x=%.2f）：∫e^{-t}/(1-xt)dt = %.8f" % (xneg, borel_val))
print("  原级数 Σ k! x^k 收敛半径 = 0，Borel 积分给出有限值")

# 3. 算子法：(1+A/n)^n → e^A，A_k=k!/2^k
print("=" * 60)
print("算子法：lim (1+A/n)^n = e^A = Σ A_k/k!，A_k=k!/2^k")
target = sum((math.factorial(k)/2**k)/math.factorial(k) for k in range(30))
print("  Σ A_k/k! = Σ (1/2)^k = %.10f（理论 2）" % target)
# 直接用原极限的有限 n 形式验证：Σ C(n,k) A_k/n^k，A_k=k!/2^k
# 化简 C(n,k)·k!/n^k = n!/(n-k)!/n^k = Π_{j=0}^{k-1}(1-j/n)，数值稳定
n = 200
finite = sum(math.prod(1 - j/n for j in range(k))/2**k for k in range(n+1))
print("  有限 n=%d 的原级数 = %.10f" % (n, finite))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].semilogy(range(15), errs, 'o-')
axes[0].axvline(int(np.argmin(errs)), color='r', ls='--')
axes[0].set_xlabel('截断项数'); axes[0].set_ylabel('误差')
axes[0].set_title('渐近级数：存在最优截断')
ks = np.arange(12)
axes[1].plot(ks, [1/2**k for k in ks], 'o-', label=r'$A_k/k!=(1/2)^k$')
axes[1].set_yscale('log'); axes[1].legend(); axes[1].set_title(r'算子法：$\sum A_k/k!=2$')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_asymptotic_borel.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
