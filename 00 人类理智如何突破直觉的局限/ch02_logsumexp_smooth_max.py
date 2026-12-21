# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：寻求一个光滑的最大值函数——logsumexp 软化 max
复现科学空间《寻求一个光滑的最大值函数》(archives/3290) 的核心推导：
| x | = lim (1/k) ln(e^{kx}+e^{-kx})  ->  max(x,y) = lim (1/k) ln(e^{kx}+e^{ky})
验证：软化误差随 k 增大按 ln(2)/k 衰减；其梯度趋于 softmax，一阶导数处处存在。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3290)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def smooth_max_2(a, b, k):
    return np.log(np.exp(k*a) + np.exp(k*b))/k

# 1. 软化误差：max(a,b) - LSE_k，一致性误差 <= ln(2)/k
a, b = 1.0, 0.3
exact = max(a, b)
ks = np.array([1, 2, 5, 10, 20, 50, 100])
errs = np.array([exact - smooth_max_2(a, b, k) for k in ks])
print("=" * 60)
print("软化 max(%.1f, %.1f)=%.3f 的误差与 ln2/k 上界：" % (a, b, exact))
for k, e in zip(ks, errs):
    print("  k=%3d  误差=%.6f  ln2/k=%.6f  满足上界=%s" % (k, e, np.log(2)/k, e <= np.log(2)/k + 1e-12))

# 2. 一元软化绝对值：|x| ≈ (1/k) ln(e^{kx}+e^{-kx}) = (1/k) ln(2 cosh kx)
x = np.linspace(-2, 2, 400)
print("=" * 60)
for k in [1, 3, 10]:
    approx = np.log(2*np.cosh(k*x))/k
    print("  k=%2d  |x| 软化后最大误差=%.6f" % (k, np.abs(approx - np.abs(x)).max()))

# 3. 梯度 -> softmax：d/da LSE = e^{ka}/(e^{ka}+e^{kb})
k = 20
aa = np.linspace(-1, 2, 400)
soft_a = np.exp(k*aa)/(np.exp(k*aa) + np.exp(k*b))
hard_a = (aa > b).astype(float)
print("=" * 60)
print("k=%d 时 dLSE/da 最大偏离阶跃 = %.4f" % (k, np.abs(soft_a - hard_a).max()))

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(ks, errs, 'o-', label='实际误差')
axes[0].plot(ks, np.log(2)/ks, 'r--', label=r'$\ln 2/k$')
axes[0].set_xscale('log'); axes[0].set_yscale('log'); axes[0].legend()
axes[0].set_title(r'软化误差 $\leq \ln 2/k$')
for k in [1, 3, 10]:
    axes[1].plot(x, np.log(2*np.cosh(k*x))/k, label='k=%d' % k)
axes[1].plot(x, np.abs(x), 'k--', lw=2, label=r'$|x|$')
axes[1].legend(); axes[1].set_title(r'$|x|$ 的光滑近似')
axes[2].plot(aa, soft_a, 'b-', label='softmax 梯度')
axes[2].plot(aa, hard_a, 'r--', label='阶跃 (max 梯度)')
axes[2].legend(); axes[2].set_title(r'$k=20$ 梯度 $\to$ softmax')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_02_logsumexp_smooth_max.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
