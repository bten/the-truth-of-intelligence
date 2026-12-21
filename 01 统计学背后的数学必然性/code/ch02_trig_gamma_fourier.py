# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：正弦/余弦级数求和 与 伽马函数的傅里叶变换之路
复现 archives/3101 与 3108：
1) Σ_{k=1}^n e^{ikθ} 是等比级数，实部/虚部给出正余弦级数的闭式：
   Σcos kθ = cos((n+1)θ/2)·sin(nθ/2)/sin(θ/2),  Σsin kθ 类似。
2) 阶乘的推广 Γ(x+1)=xΓ(x) 写成算符方程 e^D Γ=xΓ，傅里叶变换下 D→iω, x→i d/dω，
   得 dF/dω = e^{-iω}F… 解得解析形式（展示思路，说明纯实数路径的障碍）。
数值验证：复数等比求和与直接逐项求和一致；Γ 函数递推与阶乘吻合。
"""
import os
import cmath
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 1) 正余弦级数闭式验证 ---
def trig_sum_direct(n, theta):
    cs = sum(math.cos(k*theta) for k in range(1, n+1))
    sn = sum(math.sin(k*theta) for k in range(1, n+1))
    return cs, sn

def trig_sum_closed(n, theta):
    # 同时支持标量与 numpy 数组（向量化）
    sn = np.sin if isinstance(theta, np.ndarray) else math.sin
    cs = np.cos if isinstance(theta, np.ndarray) else math.cos
    s = sn(theta/2)
    C = cs((n+1)*theta/2)*sn(n*theta/2)/s
    S = sn((n+1)*theta/2)*sn(n*theta/2)/s
    return C, S

print("=" * 62)
max_err = 0.0
for n in [5, 10, 50]:
    for th in [0.3, 1.0, 2.5]:
        dc, ds = trig_sum_direct(n, th)
        cc, cs = trig_sum_closed(n, th)
        max_err = max(max_err, abs(dc-cc), abs(ds-cs))
print("正余弦级数闭式：Σe^{ikθ} 等比求和，max|闭式−逐项| = %.2e" % max_err)
print("  Σcos kθ = cos((n+1)θ/2)·sin(nθ/2)/sin(θ/2)")

# --- 2) Γ 函数递推与阶乘 ---
def gamma_float(x):
    # Lanczos 近似（够用于验证 Γ(n+1)=n!）
    g = 7
    c = [0.9999999999998099, 676.5203681218851, -1259.1392167224028,
         771.3234287776531, -176.6150291621406, 12.507343278686905,
         -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
    if x < 0.5:
        return math.pi/(math.sin(math.pi*x)*gamma_float(1-x))
    x -= 1
    a = c[0]
    for i in range(1, g+2):
        a += c[i]/(x+i)
    t = x + g + 0.5
    return math.sqrt(2*math.pi)*t**(x+0.5)*math.exp(-t)*a

print("=" * 62)
for n in [1, 2, 5, 10]:
    print("  Γ(%d+1)=%.6f, %d!=%d, 相对差=%.2e" % (n, gamma_float(n+1), n, math.factorial(n), abs(gamma_float(n+1)-math.factorial(n))/math.factorial(n)))
print("  算符方程 e^D Γ = xΓ ←→ 傅里叶侧 iω·F = i dF/dω → F=C·exp(−e^{iω})")
print("  障碍：逆变换 ∫exp(−e^{iω})e^{iωx}dω 对整数 x 被积函数周期 → 实数路径发散（需复分析）")

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
th = np.linspace(0.01, 2*math.pi-0.01, 500)
n = 20
Cc, Ss = trig_sum_closed(n, th)
axes[0].plot(th, Cc, label='Σcos kθ'); axes[0].plot(th, Ss, label='Σsin kθ')
axes[0].axhline(0, color='k', lw=0.5)
axes[0].set_xlabel('θ'); axes[0].legend(fontsize=8); axes[0].set_title('正余弦级数闭式（n=%d）'%n)

xx = np.linspace(0.5, 8, 300)
gy = [gamma_float(x) for x in xx]
axes[1].plot(xx, gy, color='tab:green', lw=1.5, label='Γ(x)')
axes[1].scatter(range(1, 8), [gamma_float(i) for i in range(1, 8)], c='r', s=30, label='Γ(n+1)=n!')
axes[1].set_xlabel('x'); axes[1].legend(fontsize=8); axes[1].set_title('伽马函数：阶乘的解析延拓')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_trig_gamma_fourier.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
