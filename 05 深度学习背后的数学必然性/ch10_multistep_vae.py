# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（二）：DDPM = 自回归式VAE
参考：https://spaces.ac.cn/archives/9152
  - 编码/解码各分解为 T 步，每个条件分布仍取正态；
  - “微小变化可用正态近似”＝用分段线性逼近一条曲线；
  - 因此单步 VAE 的拟合误差是常数，多步链的误差可以随 T 下降。
运行：python ch10_multistep_vae.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(9152)


def phi(z):
    """一个光滑、单调的非线性映射（导数 1+0.6cos(1.5z) >= 0.4）。"""
    return z + 0.4 * np.sin(1.5 * z)


lo, hi = -4.0, 4.0
zg = np.linspace(lo, hi, 20001)
wz = np.exp(-0.5 * zg ** 2) / np.sqrt(2 * np.pi)
wz /= wz.sum()
target = phi(zg)

Ts = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
mse, maxerr = [], []
for T in Ts:
    zk = np.linspace(lo, hi, T + 1)
    # 每一段用一个线性（正态条件均值）映射：即分段线性插值
    phi_T = np.interp(zg, zk, phi(zk))
    mse.append(np.sum(wz * (target - phi_T) ** 2))
    maxerr.append(np.max(np.abs(target - phi_T)))
mse = np.array(mse)
maxerr = np.array(maxerr)

# 生成分布的一维 Wasserstein 距离（同样噪声水平下比较）
n = 200000
zs = rng.normal(size=n)
noise = 0.1 * rng.normal(size=n)
x_true = phi(zs) + noise
w1 = []
for T in Ts:
    zk = np.linspace(lo, hi, T + 1)
    phi_T = np.interp(zs, zk, phi(zk))
    x_gen = phi_T + noise
    w1.append(np.mean(np.abs(np.sort(x_true) - np.sort(x_gen))))
w1 = np.array(w1)

slope_mse = np.polyfit(np.log(Ts[3:]), np.log(mse[3:]), 1)[0]
slope_max = np.polyfit(np.log(Ts[3:]), np.log(maxerr[3:]), 1)[0]
print('单步（T=1）分段线性 MSE = %.3e，最大误差 = %.3e' % (mse[0], maxerr[0]))
print('T=8 / 32 / 128 的 MSE = %.3e / %.3e / %.3e' % (mse[3], mse[5], mse[7]))
print('最大误差斜率 = %.2f（理论 -2），MSE 斜率 = %.2f（理论 -4）'
      % (slope_max, slope_mse))
print('W1(T=1)=%.4f，W1(T=128)=%.4f' % (w1[0], w1[7]))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].plot(zg, target, 'k', lw=2, label=r'$\phi(z)$')
for T, c in [(1, 'tab:red'), (4, 'tab:orange'), (32, 'tab:blue')]:
    zk = np.linspace(lo, hi, T + 1)
    axes[0].plot(zk, phi(zk), 'o--', ms=3, lw=1, color=c, label='T=%d' % T)
axes[0].set_xlabel('z'); axes[0].set_ylabel('x')
axes[0].set_title('(a) 多步 = 分段线性逼近')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

axes[1].loglog(Ts, maxerr, 'o-', label='最大误差')
axes[1].loglog(Ts, maxerr[0] / Ts ** 2, '--', label=r'$\propto 1/T^2$')
axes[1].loglog(Ts, mse, 's-', label='MSE')
axes[1].loglog(Ts, mse[0] / Ts ** 4, ':', label=r'$\propto 1/T^4$')
axes[1].set_xlabel('步数 T'); axes[1].set_ylabel('误差')
axes[1].set_title('(b) 局部误差与均方误差')
axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3, which='both')
axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))

axes[2].semilogy(Ts, w1, 's-', color='tab:green')
axes[2].set_xlabel('步数 T'); axes[2].set_ylabel(r'$W_1$（生成 vs 真实）')
axes[2].set_title('(c) 生成分布与真实分布的 $W_1$')
axes[2].grid(alpha=0.3, which='both')
axes[2].yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))
plt.tight_layout()
plt.savefig('fig_05_10_multistep_vae.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_multistep_vae.png')
