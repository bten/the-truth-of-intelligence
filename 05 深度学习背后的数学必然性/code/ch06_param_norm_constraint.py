# -*- coding: utf-8 -*-
"""
MuP 之上（4）：坚守参数的稳定性
  - 最小改动投影到谱范数球：mclip(W; tau) = U min(Sigma, tau) V^T；
  - 对比“直接缩放”这种过度干预；
  - 对比 Post Clip / Pre Decay / 朴素权重衰减的谱范数轨迹。

运行：python ch06_param_norm_constraint.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def mclip(W, tau):
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    return (U * np.minimum(s, tau)) @ Vt


def spectral(W):
    return np.linalg.svd(W, compute_uv=False)[0]


def main():
    rng = np.random.default_rng(3)
    n, m = 60, 40
    W = rng.normal(size=(n, m))
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    s = np.linspace(3.0, 0.2, m)[::-1]
    s[1], s[2] = 2.6, 2.2
    W = (U * s) @ Vt
    tau = 1.0

    W_clip = mclip(W, tau)
    W_scale = W * (tau / spectral(W))
    s_clip = np.linalg.svd(W_clip, compute_uv=False)
    s_scale = np.linalg.svd(W_scale, compute_uv=False)

    # 玩具训练：固定“数据梯度”方向 + 噪声，观察不同约束下的谱范数
    steps = 400
    eta, lam = 0.02, 0.02
    G = rng.normal(size=(n, m))
    G /= np.linalg.norm(G)
    W0 = 0.5 * np.eye(n, m)

    traj = {'无约束': [], 'Post Clip': [], 'Pre Decay': [], '缩放衰减': []}
    Wp = W0.copy()
    Wpc = W0.copy()
    Wpd = W0.copy()
    Wsd = W0.copy()
    for _ in range(steps):
        noise = rng.normal(size=(n, m)) * 0.15
        grad = G + noise
        Wp = Wp + eta * grad
        Wpc = mclip(Wpc + eta * grad, tau)
        if spectral(Wpd) > 1e-12:
            Wpd = mclip(Wpd, (1 - eta * lam) * spectral(Wpd)) + eta * grad
        else:
            Wpd = Wpd + eta * grad
        Wsd = (1 - eta * lam) * Wsd + eta * grad
        for key, val in zip(traj, [Wp, Wpc, Wpd, Wsd]):
            traj[key].append(spectral(val))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    ax.plot(s, 'o-', ms=3, label='原始奇异值')
    ax.plot(s_clip, 's--', ms=3, label='mclip(最小改动)')
    ax.plot(s_scale, 'd:', ms=3, label='直接缩放(过度干预)')
    ax.axhline(tau, color='gray', ls=':', lw=1)
    ax.set_title('谱范数约束的两种做法')
    ax.set_xlabel('奇异值序号'); ax.set_ylabel('奇异值')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.bar(['mclip', '直接缩放'],
           [np.linalg.norm(W - W_clip), np.linalg.norm(W - W_scale)],
           color=['C0', 'C1'])
    ax.set_ylabel(r'$\|W-\tilde W\|_F$')
    ax.set_title('mclip 是超球投影：改动最小')

    ax = axes[2]
    for key in traj:
        ax.plot(traj[key], label=key, lw=1.4)
    ax.axhline(tau, color='gray', ls=':', lw=1, label=r'阈值 $\tau$')
    ax.set_xlabel('训练步'); ax.set_ylabel(r'谱范数 $\|W\|_2$')
    ax.set_title('不同约束方案的谱范数轨迹')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_param_norm.png', dpi=150)

    print('原始谱范数:', spectral(W))
    print('mclip 后谱范数:', spectral(W_clip), ' F范数改动:', np.linalg.norm(W - W_clip))
    print('缩放后谱范数:', spectral(W_scale), ' F范数改动:', np.linalg.norm(W - W_scale))
    print('已保存 fig_05_06_param_norm.png')


if __name__ == '__main__':
    main()
