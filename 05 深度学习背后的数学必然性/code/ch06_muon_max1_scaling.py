# -*- coding: utf-8 -*-
"""
官方版 Muon 为什么比 MuP 版多一个 max(1, ·)？

从“特征增量 RMS 均匀性”的角度，数值验证
    alpha = sqrt(max(1, d_out / d_in))
在 din <= dout 与 din > dout 两种情形下的来源。

运行：python ch06_muon_max1_scaling.py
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


def rms(v):
    v = np.asarray(v)
    return np.linalg.norm(v) / np.sqrt(v.size)


def semi_orthogonal(din, dout, rng):
    """返回形状 (din, dout)、奇异值全为 1 的矩阵 Phi = msign(M)。"""
    M = rng.normal(size=(din, dout))
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def feature_ratio(x, Phi):
    return rms(x @ Phi) / rms(x)


def main():
    rng = np.random.default_rng(1)

    # ---------- 1. din <= dout：任意 x 都精确成立 ----------
    ratios_small = []
    for _ in range(200):
        din = rng.integers(4, 20)
        dout = rng.integers(din, 40)
        x = rng.normal(size=din)
        Phi = semi_orthogonal(din, dout, rng)
        alpha = np.sqrt(dout / din)
        ratios_small.append(alpha * feature_ratio(x, Phi))

    # ---------- 2. din > dout：各向同性 vs 极端各向异性 ----------
    iso_ratio, aniso_ratio, worst_ratio = [], [], []
    for _ in range(300):
        dout = rng.integers(4, 16)
        din = rng.integers(dout + 1, 40)
        Phi = semi_orthogonal(din, dout, rng)
        alpha = 1.0                     # KellerJordan 版在 din>dout 取 alpha=1

        x_iso = rng.normal(size=din)
        iso_ratio.append(feature_ratio(x_iso, Phi))

        # 构造最坏情形：x 的能量全部落在被保留的 dout 个方向上
        U, _, _ = np.linalg.svd(Phi, full_matrices=True)
        x_worst = U[:, 0]
        aniso_ratio.append(feature_ratio(x_worst, Phi))
        worst_ratio.append(alpha * np.sqrt(din / dout))

    # ---------- 3. 三种 alpha 的对比曲线 ----------
    din = 16
    douts = np.arange(2, 65)
    alphas = {
        '朴素 alpha=1': np.ones_like(douts, dtype=float),
        'MuP alpha=sqrt(dout/din)': np.sqrt(douts / din),
        'KellerJordan alpha=sqrt(max(1,dout/din))': np.sqrt(np.maximum(1.0, douts / din)),
    }
    # 更直观：直接画 alpha 曲线
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    for k, a in alphas.items():
        ax.plot(douts / din, a, label=k, lw=2)
    ax.axvline(1.0, color='gray', ls='--', lw=1)
    ax.set_xscale('log')
    ax.set_title('三种 alpha 随宽高比 dout/din 的变化')
    ax.set_xlabel(r'$d_{out}/d_{in}$'); ax.set_ylabel(r'$\alpha$')
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    r = np.linspace(1.0, 10.0, 200)
    ax.plot(r, np.sqrt(1.0 / r), label=r'$\alpha=1$（未补偿）')
    ax.plot(r, np.ones_like(r), '--', lw=2,
            label=r'$\alpha=\sqrt{d_{out}/d_{in}}$（补偿后）')
    ax.set_title('din <= dout：补偿后 RMS 比恒为 1')
    ax.set_xlabel(r'$d_{out}/d_{in}$'); ax.set_ylabel(r'$\|\Delta y\|_{RMS}/\|x\|_{RMS}$')
    ax.legend(fontsize=8)
    ax.text(0.35, 0.25, f'随机测试均值 = {np.mean(ratios_small):.6f}\n'
                        f'标准差 = {np.std(ratios_small):.2e}',
            transform=ax.transAxes, fontsize=9)

    ax = axes[1, 0]
    ax.hist(iso_ratio, bins=30, alpha=0.75, label='各向同性 x（alpha=1）')
    ax.hist(aniso_ratio, bins=30, alpha=0.75, label='极端各向异性 x')
    ax.set_title('din > dout：alpha=1 只在各向同性时平均成立')
    ax.set_xlabel(r'$\|\Delta y\|_{RMS}/\|x\|_{RMS}$'); ax.set_ylabel('频数')
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    tau = np.linspace(1.0, 0.0, 100)
    ratio = 3.0
    alpha_sched = np.sqrt(np.maximum(tau, 1.0 / ratio))
    ax.plot(tau, alpha_sched, lw=2)
    ax.axhline(np.sqrt(1.0 / ratio), color='C2', ls='--', label='MuP 版极限')
    ax.axhline(1.0, color='C3', ls=':', label='KellerJordan 版起点')
    ax.set_title(r'渐变方案 $\alpha=\sqrt{\max(\tau_t,d_{out}/d_{in})}$'
                 '（示例 dout/din=1/3）')
    ax.set_xlabel(r'$\tau_t$'); ax.set_ylabel(r'$\alpha$'); ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_05_06_muon_max1.png', dpi=150)
    print(f'din<=dout RMS 比均值: {np.mean(ratios_small):.8f}')
    print(f'din<=dout RMS 比标准差: {np.std(ratios_small):.2e}')
    print(f'din>dout 各向同性均值: {np.mean(iso_ratio):.4f} (alpha=1)')
    print(f'din>dout 最坏情形均值: {np.mean(aniso_ratio):.4f}'
          f' (理论 sqrt(din/dout) 均值 {np.mean(worst_ratio):.4f})')
    print('已保存 fig_05_06_muon_max1.png')


if __name__ == '__main__':
    main()
