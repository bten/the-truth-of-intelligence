# -*- coding: utf-8 -*-
"""
局部余弦相似度大，全局余弦相似度一定也大吗？
  - 分解式：cos(x,y) 是各块余弦按范数乘积加权的平均；
  - 下界不存在：让某些块的范数趋于 0，全局余弦可以趋于 0；
  - 上界：cos(x,y) <= max_k cos(x_k, y_k)；
  - 与辛普森悖论同源：皮尔逊相关系数 = 中心化数据的余弦。

参考：苏剑林《局部余弦相似度大，全局余弦相似度一定也大吗？》
      https://spaces.ac.cn/archives/9931

运行：python ch06_local_global_cosine.py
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


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    # ---------- 1. 显式反例 ----------
    x = np.array([1.0, 1.0])
    y = np.array([1.0, 2.0])
    print(f'反例 x={x}, y={y}: 局部余弦={cos(x[:1], y[:1]):.4f},'
          f'{cos(x[1:], y[1:]):.4f}，全局余弦={cos(x, y):.4f}')

    # ---------- 2. 范数比扫描：局部余弦全为 1，全局余弦趋于 0 ----------
    block_dim = 8
    rng = np.random.default_rng(0)
    u = rng.normal(size=block_dim)
    u /= np.linalg.norm(u)
    v = u.copy()                      # 两块方向完全一致，局部余弦恒为 1

    ratios = np.logspace(-2, 0, 40)    # b / a
    globals_ = []
    for r in ratios:
        a_norm = 1.0
        b_norm = r
        xx = np.concatenate([a_norm * u, b_norm * v])
        yy = np.concatenate([b_norm * u, a_norm * v])
        globals_.append(cos(xx, yy))

    # ---------- 3. 蒙特卡洛：局部余弦都不小于 0.9，全局余弦可以接近 0 ----------
    N = 5000
    global_samples = []
    for _ in range(N):
        u1 = rng.normal(size=block_dim)
        u1 /= np.linalg.norm(u1)
        u2 = rng.normal(size=block_dim)
        u2 /= np.linalg.norm(u2)
        # 把第二块方向调到与第一块夹角不超过约 25 度
        u2 = 0.9 * u1 + 0.435 * (u2 - (u2 @ u1) * u1) / \
            np.linalg.norm(u2 - (u2 @ u1) * u1)
        u2 /= np.linalg.norm(u2)
        a_norm = 10 ** rng.uniform(-2, 0)
        b_norm = 10 ** rng.uniform(-2, 0)
        xx = np.concatenate([a_norm * u1, b_norm * u2])
        yy = np.concatenate([b_norm * u1, a_norm * u2])
        if cos(xx[:block_dim], yy[:block_dim]) < 0.85:
            continue
        if cos(xx[block_dim:], yy[block_dim:]) < 0.85:
            continue
        global_samples.append(cos(xx, yy))

    # ---------- 4. 辛普森悖论：两组各自完全正相关，合并后负相关 ----------
    A = np.array([[1.0, 4.0], [1.5, 4.5], [2.0, 5.0]])
    B = np.array([[3.0, 1.0], [3.5, 1.5], [4.0, 2.0]])
    allpts = np.vstack([A, B])

    def pearson(P):
        return np.corrcoef(P[:, 0], P[:, 1])[0, 1]

    def slope(P):
        return np.polyfit(P[:, 0], P[:, 1], 1)[0]

    print(f'辛普森悖论：A 组 r={pearson(A):.4f}, 斜率={slope(A):.2f}；'
          f'B 组 r={pearson(B):.4f}, 斜率={slope(B):.2f}；'
          f'合并 r={pearson(allpts):.4f}, 斜率={slope(allpts):.2f}')
    print(f'蒙特卡洛：局部余弦均 >= 0.85 时，全局余弦最小值={min(global_samples):.4f}，'
          f'中位数={np.median(global_samples):.4f}')

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    ax = axes[0]
    ax.semilogx(ratios, globals_, 'o-', ms=3)
    ax.axhline(1.0, color='gray', ls=':', label='局部余弦 = 1')
    ax.set_xlabel('块范数比 b/a')
    ax.set_ylabel('全局余弦')
    ax.set_title('局部全为 1，全局可任意接近 0')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist(global_samples, bins=40, color='steelblue', alpha=0.85)
    ax.axvline(0.0, color='r', ls='--', lw=1)
    ax.set_xlabel('全局余弦')
    ax.set_ylabel('频数')
    ax.set_title('局部余弦 ≥ 0.85 的样本：全局余弦分布')
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.scatter(A[:, 0], A[:, 1], color='tab:blue', label='批次 A (r=1)')
    ax.scatter(B[:, 0], B[:, 1], color='tab:red', label='批次 B (r=1)')
    xs = np.linspace(0.8, 4.2, 10)
    kA, bA = np.polyfit(A[:, 0], A[:, 1], 1)
    kB, bB = np.polyfit(B[:, 0], B[:, 1], 1)
    kAll, bAll = np.polyfit(allpts[:, 0], allpts[:, 1], 1)
    ax.plot(xs, kA * xs + bA, color='tab:blue', lw=1)
    ax.plot(xs, kB * xs + bB, color='tab:red', lw=1)
    ax.plot(xs, kAll * xs + bAll, 'k--', lw=1.2, label=f'合并 (r={pearson(allpts):.2f})')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('辛普森悖论：组内正相关，组间负相关')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_local_global_cos.png', dpi=150)
    print('已保存 fig_05_06_local_global_cos.png')


if __name__ == '__main__':
    main()
