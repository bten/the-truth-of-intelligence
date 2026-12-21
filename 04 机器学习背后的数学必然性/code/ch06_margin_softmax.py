# -*- coding: utf-8 -*-
"""
从三角不等式到 Margin Softmax
  排序要求 d(z1,z3) < d(z1,z2)，三角不等式给出充分条件
      d(z1,c1) + d(z3,c1) + d(z2,c2) < d(z1,c2)，
  多出来的两项就是 margin m；对余弦打分再做一次开根号换算，就得到
      L = log(1 + sum_{i>=2} exp(s*(cos(z,c_i) + m - cos(z,c_1))))。
  本脚本验证：分类正确不等于可检索，以及 margin 把决策边界推移了多少度。

参考：苏剑林《从三角不等式到Margin Softmax》
      https://spaces.ac.cn/archives/8656

运行：python ch06_margin_softmax.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(8656)
K, per = 3, 90
angles = np.deg2rad(np.arange(K) * 360 / K)
centers = np.c_[np.cos(angles), np.sin(angles)]


def sample(spread, rng):
    """每个类 per 个样本：类中心附近做角向 + 径向扰动。"""
    labels = np.repeat(np.arange(K), per)
    th = angles[labels] + rng.normal(scale=spread, size=K * per)
    rad = 1.0 + rng.normal(scale=0.10, size=K * per)
    Z = np.c_[rad * np.cos(th), rad * np.sin(th)]
    return Z / np.linalg.norm(Z, axis=1, keepdims=True), labels


def acc_pair(Zn, labels):
    cls = (Zn @ centers.T).argmax(1)
    nn = np.argsort(-(Zn @ Zn.T), axis=1)[:, 1]
    return (cls == labels).mean(), (labels[nn] == labels).mean()


Zn, labels = sample(0.75, rng)
acc_cls, acc_nn = acc_pair(Zn, labels)
print('角向标准差 0.75 时：分类准确率 = %.4f，检索准确率 = %.4f，落差 = %.4f'
      % (acc_cls, acc_nn, acc_cls - acc_nn))

spreads = np.linspace(0.1, 0.85, 10)
curve = np.array([np.mean([acc_pair(*sample(s, np.random.default_rng(100 + 7 * i + t)))
                           for t in range(3)], axis=0)
                  for i, s in enumerate(spreads)])
print('最差处（标准差 0.85）：分类 = %.4f，检索 = %.4f'
      % (curve[-1, 0], curve[-1, 1]))


def boundary_angle(m):
    """类 c1(0°) 与 c2(120°) 的边界角：解 cos(phi) + m = cos(120°-phi)。"""
    phi = np.deg2rad(np.linspace(0, 120, 2000001))
    f = np.cos(phi) + m - np.cos(np.deg2rad(120) - phi)
    return np.rad2deg(phi[np.argmin(np.abs(f))])


for m in [0.0, 0.2, 0.4]:
    print('margin m=%.1f：边界角 = %.4f°（公式 60 + asin(m/sqrt(3)) = %.4f°）'
          % (m, boundary_angle(m),
             60 + np.rad2deg(np.arcsin(min(m / np.sqrt(3), 1.0)))))

s, phi = 10.0, np.linspace(0, 120, 400)
dlt = np.cos(np.deg2rad(phi)) - np.cos(np.deg2rad(120 - phi))
loss0, loss1 = np.log1p(np.exp(s * dlt)), np.log1p(np.exp(s * (dlt + 0.2)))
print('phi=60° 处：m=0 的损失 = %.6f，m=0.2 的损失 = %.6f'
      % (np.log1p(np.exp(0.0)), np.log1p(np.exp(s * 0.2))))

fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))
Z = Zn
for k in range(K):
    ax[0].scatter(Z[labels == k, 0], Z[labels == k, 1], s=12, alpha=0.55)
    ax[0].scatter(*centers[k], marker='*', s=240, edgecolor='k')
lim = 1.4
for m, c in zip([0.0, 0.2, 0.4], ['k', 'tab:red', 'tab:blue']):
    a = np.deg2rad(boundary_angle(m))
    ax[0].plot([0, lim * np.cos(a)], [0, lim * np.sin(a)], c, ls='--',
               label='m=%.1f，边界 %.1f°' % (m, np.rad2deg(a)))
ax[0].set_xlim(-lim, lim)
ax[0].set_ylim(-lim, lim)
ax[0].set_aspect('equal')
ax[0].set_xlabel('特征第 1 维')
ax[0].set_ylabel('特征第 2 维')
ax[0].set_title('margin 推动类 1 / 类 2 的边界角')
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].plot(spreads, curve[:, 0], 'o-', label='分类准确率（最近类中心）')
ax[1].plot(spreads, curve[:, 1], 's-', label='检索准确率（最近邻同类）')
ax[1].fill_between(spreads, curve[:, 1], curve[:, 0], color='tab:red', alpha=0.15)
ax[1].set_xlabel('类内角向标准差')
ax[1].set_ylabel('准确率')
ax[1].set_title('分类对 ≠ 检索对：类内直径造成的落差')
ax[1].legend(fontsize=8, loc='lower left')
ax[1].grid(alpha=0.3)

ax[2].plot(phi, loss0, label='m=0（普通 softmax）')
ax[2].plot(phi, loss1, label='m=0.2（AM-Softmax）')
ax[2].axvline(60, color='gray', ls=':')
ax[2].set_xlabel('样本相对类中心的方位角（度）')
ax[2].set_ylabel('AM-Softmax 损失')
ax[2].set_title('margin 压缩“判为正确”的角度区间')
ax[2].legend()
ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_06_margin.png', dpi=130)
print('已保存 fig_04_06_margin.png')
