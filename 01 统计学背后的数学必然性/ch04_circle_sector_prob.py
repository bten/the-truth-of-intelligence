# -*- coding: utf-8 -*-
"""
圆内随机 n 点在同一个圆心角为 theta 的扇形的概率
  - 等价于圆周上 n 点把圆周分成 n 段，最长弧大于 2*pi - theta；
  - 单位线段被 n-1 个随机点分成 n 段，任 k 段都大于 x 的概率为 (1-kx)^(n-1)；
  - 容斥给出 P = sum_k (-1)^(k-1) C(n,k) (1-kx)_+^(n-1)，x = 1 - theta/(2*pi)。

参考：苏剑林《圆内随机n点在同一个圆心角为θ的扇形的概率》
      https://spaces.ac.cn/archives/9324

运行：python ch04_circle_sector_prob.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from math import comb

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(2022)


def prob_formula(n, theta):
    """容斥公式：x = 1 - theta/(2pi)，只累加 1-kx>0 的项。"""
    x = 1.0 - theta / (2.0 * np.pi)
    total = 0.0
    for k in range(1, n + 1):
        t = 1.0 - k * x
        if t <= 0:
            break
        total += (-1) ** (k - 1) * comb(n, k) * t ** (n - 1)
    return float(total)


def mc_prob(n, theta, trials=200000):
    """蒙特卡洛：圆周上均匀取 n 个角，检验最长弧是否 >= 2pi - theta。"""
    ang = np.sort(rng.random((trials, n)) * 2 * np.pi, axis=1)
    gaps = np.diff(ang, axis=1)
    wrap = ang[:, 0] + 2 * np.pi - ang[:, -1]
    max_gap = np.maximum(gaps.max(axis=1), wrap)
    return float(np.mean(max_gap >= 2 * np.pi - theta - 1e-12))


print("n   theta(deg)   解析值     蒙特卡洛    偏差")
cases = [(4, 180), (4, 120), (3, 180), (5, 90), (4, 200), (4, 300)]
for n, deg in cases:
    th = np.deg2rad(deg)
    f = prob_formula(n, th)
    m = mc_prob(n, th)
    print("%d   %8.1f   %.6f   %.6f   %+.2e" % (n, deg, f, m, f - m))

# theta <= pi 时闭式解 n*(theta/2pi)^(n-1)
print("\ntheta<=pi 的闭式解核验：")
for n, deg in [(4, 90), (4, 180), (6, 60)]:
    th = np.deg2rad(deg)
    closed = n * (th / (2 * np.pi)) ** (n - 1)
    print("  n=%d theta=%d deg：容斥 %.10f，闭式 %.10f，差 %.2e"
          % (n, deg, prob_formula(n, th), closed, abs(prob_formula(n, th) - closed)))

# theta>pi 时需多项：theta=200deg 与全项恒等式
print("\ntheta>pi：n=4 theta=200deg 解析 %.6f，只用首项 %.6f"
      % (prob_formula(4, np.deg2rad(200)), 4 * (200 / 360.0) ** 3))
print("n=4 theta=350deg（x<1/n，全项）解析 %.10f" % prob_formula(4, np.deg2rad(350)))

# 直接按圆内均匀点模拟（验证角度确实均匀）
trials = 100000
r = np.sqrt(rng.random((trials, 4)))
a = rng.random((trials, 4)) * 2 * np.pi
ang = np.sort(a, axis=1)
gaps = np.diff(ang, axis=1)
wrap = ang[:, 0] + 2 * np.pi - ang[:, -1]
max_gap = np.maximum(gaps.max(axis=1), wrap)
print("圆内均匀点直接模拟 theta=180deg：%.6f（题解 0.5）"
      % np.mean(max_gap >= np.pi - 1e-12))

ths = np.linspace(0.05, 2 * np.pi, 240)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
for n in range(2, 7):
    axes[0].plot(np.degrees(ths), [prob_formula(n, t) for t in ths], label='n=%d' % n)
axes[0].set_xlabel('扇形圆心角 theta（度）')
axes[0].set_ylabel('概率')
axes[0].set_title('n 个点落在同一扇形内的概率')
axes[0].legend()
axes[0].grid(alpha=0.3)

for n in (3, 4, 5):
    degs = np.array([60, 90, 120, 180, 240, 300])
    vals = [mc_prob(n, np.deg2rad(d), 60000) for d in degs]
    axes[1].plot(degs, vals, 'o', label='n=%d 蒙特卡洛' % n)
    axes[1].plot(degs, [prob_formula(n, np.deg2rad(d)) for d in degs], 'k-', lw=0.8)
axes[1].set_xlabel('theta（度）')
axes[1].set_ylabel('概率')
axes[1].set_title('解析曲线与蒙特卡洛点')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_04_circle_sector.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_01_04_circle_sector.png")
