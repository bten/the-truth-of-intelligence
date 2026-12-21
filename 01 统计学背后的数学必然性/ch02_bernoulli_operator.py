# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：算符的艺术——差分、微分与伯努利数
复现 archives/3018 与 3108 的核心算子恒等式：
  f(x+t)=e^{tD}f(x),  D=d/dx；  Δ=e^D−1，故 D=ln(1+Δ)=Δ−Δ²/2+Δ³/3−…
  伯努利数由 t/(e^t−1)=Σ B_n t^n/n! 定义，是 D 与 Δ 之间的桥梁。
数值验证：用 e^{tD} 的截断级数求多项式平移值；算 D=ln(1+Δ) 的系数验证伯努利数。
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

# --- 1) e^{tD} 作用于多项式 = 平移 ---
# f(x)=x³+2x²+x+1，多项式求导用有限差分近似（或直接系数）
def f(x):
    return x**3 + 2*x**2 + x + 1

# 用中心差分近似各阶导数，再算 e^{tD}f = Σ t^k/k! f^{(k)}(x)
def expD_f(x, t, K=4, h=1e-3):
    total = 0.0
    for k in range(K+1):
        # k 阶导数（用前向差分的二项式组合）
        deriv = 0.0
        for j in range(k+1):
            deriv += (-1)**(k-j)*math.comb(k, j)*f(x + j*h)
        deriv /= h**k
        total += t**k/math.factorial(k)*deriv
    return total

x0, t0 = 1.5, 0.7
print("=" * 62)
print("e^{tD}f(x)=f(x+t)：f(%g+%g)=%f, e^{tD}f=%f, 差=%.2e"
      % (x0, t0, f(x0+t0), expD_f(x0, t0), abs(f(x0+t0)-expD_f(x0, t0))))

# --- 2) 伯努利数（用递推 Σ_{k=0}^{n} C(n+1,k) B_k = 0） ---
N = 12
B = [1.0]
for n in range(1, N):
    s = sum(math.comb(n+1, k)*B[k] for k in range(n))
    B.append(-s/(n+1))
print("=" * 62)
print("伯努利数 B_0..B_10：")
print("  ", ["%.6g"%b for b in B[:11]])
print("  奇次项 B_3,B_5,B_7,B_9 =", [round(B[k],10) for k in [3,5,7,9]], "（均为 0，除 B_1）")

# --- 3) D = ln(1+Δ) 的系数与伯努利数关系 ---
# ln(1+Δ)/Δ = Σ B_n (-Δ)^n / (n+1)! 的变形；这里验证形式级数的前几项
# ln(1+x) = x - x²/2 + x³/3 - …
coeffs_ln = [(-1)**(k+1)/k for k in range(1, 7)]
print("=" * 62)
print("D=ln(1+Δ)=Δ−Δ²/2+Δ³/3−…，系数：", ["%.4f"%c for c in coeffs_ln])

# --- 4) 用伯努利数求幂和 Σ_{i=1}^{n} i^p ---
def sum_powers(n, p):
    Bb = B[:]          # Faulhaber 公式采用 B₁=+1/2 约定
    Bb[1] = 0.5
    return sum(Bb[k]*math.comb(p+1, k)*n**(p+1-k)/(p+1) for k in range(p+1))
for p in [1, 2, 3]:
    n = 10
    print("  Σi^%d (i=1..%d) = %.1f（伯努利公式），直接和 = %d" % (p, n, sum_powers(n, p), sum(i**p for i in range(1, n+1))))

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
xs = np.linspace(0, 3, 200)
axes[0].plot(xs, f(xs), label='f(x)=x³+2x²+x+1')
axes[0].plot(xs, f(xs+t0), '--', label='f(x+t)')
axes[0].scatter([x0], [f(x0+t0)], c='r', s=50, zorder=5, label='e^{tD}f 验证点')
axes[0].legend(fontsize=8); axes[0].set_xlabel('x'); axes[0].set_title('算符平移 e^{tD}f(x)=f(x+t)')

nn = np.arange(N)
axes[1].bar(nn, np.log1p(np.abs(B)), color='tab:blue')
axes[1].set_xlabel('n'); axes[1].set_ylabel('log(1+|B_n|)')
axes[1].set_title('伯努利数：奇次项(除B₁)为0，偶数项发散增长')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_bernoulli_operator.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
