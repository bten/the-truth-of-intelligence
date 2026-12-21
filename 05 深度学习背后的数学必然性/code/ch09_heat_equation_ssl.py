# -*- coding: utf-8 -*-
"""
用热传导方程来指导自监督学习：邻居特征只差同一个线性变换
  - 拉普拉斯方程的一阶化：dz/dx=Az, dz/dy=Bz，于是 z(x+h,y)≈(I+hA)z(x,y)
  - QB-Heat：只输入中心一块，靠该递推补全 feature map，再送 decoder 重建
  - 验证：A,B 可由可见区域最小二乘估出；补全误差比"填零/填常数"小三个量级以上；
         单步递推误差随步长按 h^2 衰减；S=-A^2B^-2 时二阶方程成立

参考：苏剑林《用热传导方程来指导自监督学习》
      https://spaces.ac.cn/archives/9359

运行：python ch09_heat_equation_ssl.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

A = np.diag([-0.6, 0.25])
B = np.diag([0.15, -0.45])
Z0 = np.array([1.0, 0.8])
DIR = np.array([0.5, -0.7])


def field(n, amp=0.0):
    """z(x,y) = exp(Ax+By) z0 + amp*sin(3πx)cos(2πy)*DIR，第一轴是 x。"""
    h = 1.0 / (n - 1)
    xs = np.arange(n) * h
    z = np.zeros((n, n, 2))
    for k in range(2):
        z[:, :, k] = Z0[k] * np.exp(A[k, k] * xs)[:, None] * np.exp(B[k, k] * xs)[None, :]
    if amp:
        xx, yy = np.meshgrid(xs, xs, indexing='ij')
        z += amp * np.sin(np.pi * xx)[:, :, None] * np.cos(1.3 * np.pi * yy)[:, :, None] * DIR
    return z, h


def estimate_ops(z, h, r0, r1, c0, c1):
    """从中心 patch 的有限差分最小二乘估 A（沿 x）、B（沿 y）。"""
    base = z[r0:r1 - 1, c0:c1 - 1].reshape(-1, 2)
    zx = ((z[r0 + 1:r1, c0:c1 - 1] - z[r0:r1 - 1, c0:c1 - 1]) / h).reshape(-1, 2)
    zy = ((z[r0:r1 - 1, c0 + 1:c1] - z[r0:r1 - 1, c0:c1 - 1]) / h).reshape(-1, 2)
    Ah = np.linalg.lstsq(base, zx, rcond=None)[0].T
    Bh = np.linalg.lstsq(base, zy, rcond=None)[0].T
    return Ah, Bh


def complete(z, h, r0, r1, c0, c1, Ah, Bh):
    """只用中心 patch + 一阶递推补全整张 feature map。"""
    n = z.shape[0]
    out = np.zeros_like(z)
    out[r0:r1, c0:c1] = z[r0:r1, c0:c1]
    Ix = np.linalg.inv(np.eye(2) + h * Ah)          # 沿 x 往回退一步
    Iy = np.linalg.inv(np.eye(2) + h * Bh)          # 沿 y 往回退一步
    for j in range(c0, c1):
        for i in range(r0 - 1, -1, -1):
            out[i, j] = Ix @ out[i + 1, j]
        for i in range(r1, n):
            out[i, j] = (np.eye(2) + h * Ah) @ out[i - 1, j]
    for i in range(n):
        for j in range(c0 - 1, -1, -1):
            out[i, j] = Iy @ out[i, j + 1]
        for j in range(c1, n):
            out[i, j] = (np.eye(2) + h * Bh) @ out[i, j - 1]
    return out


def main():
    n = 32
    r0, r1, c0, c1 = 12, 20, 12, 20

    # ---------- 1. 一阶系统与二阶方程的残差（干净指数场，内部点） ----------
    zc, h = field(n)
    zx = np.gradient(zc, h, axis=0)[2:-2, 2:-2]
    res1 = np.abs(zx - zc[2:-2, 2:-2] @ A.T).max() / np.abs(zx).max()
    S = -A @ A @ np.linalg.inv(B @ B)
    zxx = np.gradient(np.gradient(zc, h, axis=0), h, axis=0)[2:-2, 2:-2]
    zyy = np.gradient(np.gradient(zc, h, axis=1), h, axis=1)[2:-2, 2:-2]
    res2 = np.abs(zxx + zyy @ S.T).max() / np.abs(zxx).max()
    print('一阶系统 dz/dx=Az 的中心差分残差：%.2e' % res1)
    print('二阶方程 z_xx + S z_yy 的中心差分残差：%.2e（S=-A^2B^-2）' % res2)

    # ---------- 2. 从 patch 估算子（真实场带一点非指数的扰动） ----------
    z, h = field(n, amp=0.02)
    Ah, Bh = estimate_ops(z, h, r0, r1, c0, c1)
    print('估出的 A 对角 =%s（真值 %s）' % (np.round(np.diag(Ah), 4), np.diag(A)))
    print('估出的 B 对角 =%s（真值 %s）' % (np.round(np.diag(Bh), 4), np.diag(B)))

    # ---------- 3. 补全误差 vs 填零 / 填常数 ----------
    rec = complete(z, h, r0, r1, c0, c1, Ah, Bh)
    mask = np.ones((n, n), bool)
    mask[r0:r1, c0:c1] = False
    mse_rec = ((rec - z) ** 2)[mask].mean()
    mse_zero = (z ** 2)[mask].mean()
    fill = z[r0:r1, c0:c1].mean(axis=(0, 1))
    mse_const = ((z - fill) ** 2)[mask].mean()
    print('补全 MSE=%.2e；填零 MSE=%.2e；填 patch 均值 MSE=%.2e'
          % (mse_rec, mse_zero, mse_const))
    print('相对填零降低 %.0f 倍，相对填均值降低 %.0f 倍'
          % (mse_zero / mse_rec, mse_const / mse_rec))

    # ---------- 4. 递推误差随步长的阶 ----------
    hs, errs = [], []
    for n2 in [8, 16, 32, 64]:
        z2, h2 = field(n2)
        e = 0.0
        for i in range(n2 - 1):
            step = ((np.eye(2) + h2 * A) @ z2[i].T).T
            e = max(e, np.abs(step - z2[i + 1]).max() / np.abs(z2[i + 1]).max())
        hs.append(h2); errs.append(e)
    print('单步递推的最大相对误差：%s'
          % ', '.join('h=1/%d:%.2e' % (round(1 / h_), e) for h_, e in zip(hs, errs)))
    print('误差对 h 的双对数斜率：%.3f（理论 2）' % np.polyfit(np.log(hs), np.log(errs), 1)[0])

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    im = ax.imshow(rec[:, :, 0], cmap='viridis')
    ax.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0,
                               fill=False, edgecolor='w', lw=1.5, ls='--'))
    ax.set_title('用一阶递推补全的特征场（虚线框为输入 patch）')
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1]
    ax.loglog(hs, errs, 'o-', label='实测单步误差')
    ax.loglog(hs, errs[0] * (np.array(hs) / hs[0]) ** 2, 'k--', label='h^2 参考线')
    ax.set_xlabel('网格步长 h'); ax.set_ylabel('相对误差')
    ax.set_title('离散化误差二阶收敛')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: '%.0e' % v))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%.0e' % v))
    ax.legend(fontsize=9); ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_09_heat_ssl.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
