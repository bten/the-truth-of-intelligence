# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：当概率遇上复变
复现 archives/2550、2573、2609、2555：生成函数 -> 随机游走基本公式 -> 路径积分 -> 傅里叶变换。
验证：二项分布系数由 (z+z^{-1})^n/2^n 展开得到；特征函数 (cos omega)^n；
中心极限定理高斯逼近；傅里叶变换可由 Laurent 级数联想得到。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import comb, sqrt, pi

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 1) 生成函数系数 = 随机游走概率 ---
def walk_pmf(n):
    ks = np.arange(-n, n+1, 2)
    probs = np.array([comb(n, (n+k)//2)/2**n for k in ks])
    return ks, probs

ks, probs = walk_pmf(40)
print('随机游走概率和 =', probs.sum(), ' 理论 = 1')

# --- 2) 特征函数 (cos omega)^n 与 PMF 的傅里叶关系 ---
omega = np.linspace(0, 2*np.pi, 2000)
cf = np.cos(omega)**40
cf_from_pmf = np.array([np.sum(probs*np.cos(ks*w)) for w in omega[::20]])
print('特征函数最大误差 =', np.max(np.abs(cf[::20] - cf_from_pmf)))

# --- 3) CLT 高斯逼近 ---
n = 200
ks2, p2 = walk_pmf(n)
gauss = np.exp(-ks2**2/(2*n))/sqrt(2*pi*n)
print('CLT 最大概率误差 =', np.max(np.abs(p2-gauss)))

# --- 4) 路径积分视角：扩散标度 Delta s^2 = alpha Delta t 下的高斯核 ---
alpha = 1.0
t = 1.0
xs = np.linspace(-4, 4, 300)
kernel = np.exp(-xs**2/(2*alpha*t))/sqrt(2*pi*alpha*t)
print('高斯核归一性（数值积分） =', np.trapezoid(kernel, xs))

# --- 5) 傅里叶变换的 Laurent 联想：矩形函数的 sinc 谱 ---
K = 60
w = np.linspace(-8, 8, 600)
F = np.array([sum(np.exp(-1j*wi*k)/2 for k in range(-K, K+1)) for wi in w])
F_th = np.sin((K+0.5)*w)/(2*np.sin(w/2))
mask = np.abs(w) > 1e-6
print('Laurent->傅里叶 谱最大误差（远离奇点） =', np.max(np.abs(F[mask]-F_th[mask])))

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].bar(ks[::2], probs[::2], width=1.6, alpha=.7, color='#5470c6', label='n=40 PMF')
ax[0].plot(ks2[::2], gauss[::2], 'r--', lw=1.5, label='CLT n=200 (缩放后)')
ax[0].legend(fontsize=8); ax[0].set_title('生成函数系数 → 随机游走分布')
ax[1].plot(omega, cf, color='#2f9e44', label='(cos w)^40')
ax[1].plot(omega[::20], cf_from_pmf, 'o', ms=3, color='#c23531', label='PMF 傅里叶和')
ax[1].legend(fontsize=8); ax[1].set_title('特征函数')
ax[2].plot(w, F.real, color='#5470c6', label='Laurent 求和')
ax[2].plot(w, F_th, '--', color='#c23531', label='sinc 型闭式')
ax[2].set_ylim(-12, 62); ax[2].legend(fontsize=8)
ax[2].set_title('傅里叶变换的复指数视角')
fig.suptitle('概率 ↔ 复变：生成函数、特征函数与路径积分的同构')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_analytic_probability.png')
fig.savefig(out, dpi=140)
print('已生成', out)
