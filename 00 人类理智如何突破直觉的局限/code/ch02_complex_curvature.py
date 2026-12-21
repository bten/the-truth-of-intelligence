# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：平面曲线曲率的复数表示
复现 archives/2403：把平面曲线写成复值函数 z(t)=x(t)+i y(t)，
则有向曲率 kappa = Im(conj(z') z'') / |z'|^3。
验证圆（曲率常数 1/R）与抛物线 y=x^2（曲率 2/(1+4x^2)^{3/2}）。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def curvature(z, dz, ddz):
    return np.imag(np.conj(dz)*ddz) / np.abs(dz)**3

# 圆 z = R e^{it}
R = 2.5
t = np.linspace(0, 2*np.pi, 500)
z = R*np.exp(1j*t)
dz = 1j*R*np.exp(1j*t)
ddz = -R*np.exp(1j*t)
k_circle = curvature(z, dz, ddz)
print('圆的曲率均值 =', k_circle.mean(), ' 理论 =', 1/R,
      ' 最大偏差 =', np.max(np.abs(k_circle - 1/R)))

# 抛物线 z = x + i x^2
x = np.linspace(-2, 2, 500)
zp = x + 1j*x**2
dzp = 1 + 2j*x
ddzp = 2j + 0j*x
k_para = curvature(zp, dzp, ddzp)
k_theory = 2/(1 + 4*x**2)**1.5
print('抛物线曲率最大偏差 =', np.max(np.abs(k_para - k_theory)))

# 弧长参数化的单位切向量角度 theta(s)，kappa = dtheta/ds
theta = np.unwrap(np.angle(dzp))
k_from_theta = np.gradient(theta, x[1]-x[0])/np.abs(dzp)
mask = slice(5, -5)
print('两种曲率公式最大偏差 =', np.max(np.abs(k_from_theta[mask] - k_para[mask])))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sc = ax[0].scatter(zp.real, zp.imag, c=k_para, cmap='coolwarm', s=12)
ax[0].plot(zp.real, zp.imag, 'k-', lw=.8, alpha=.4)
ax[0].set_aspect('equal'); ax[0].grid(alpha=.3)
ax[0].set_title('抛物线 y=x² 按曲率着色')
plt.colorbar(sc, ax=ax[0], label='kappa')
ax[1].plot(x, k_para, label='复数公式')
ax[1].plot(x, k_theory, '--', label='教科书公式')
ax[1].set_xlabel('x'); ax[1].set_ylabel('kappa')
ax[1].legend(); ax[1].grid(alpha=.3)
ax[1].set_title('曲率随 x 的变化')
fig.suptitle('复数表示下 Im(conj(z\') z\'\')/|z\'|³ 给出有向曲率')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_02_complex_curvature.png')
fig.savefig(out, dpi=140)
print('已生成', out)
