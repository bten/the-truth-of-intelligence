# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（二十一）：中值定理加速 ODE 采样
  - 扩散 ODE：dx/dt = v_theta(x,t)，欧拉法即 DDIM；
  - 积分中值定理只对一维标量成立，高维靠“轨迹近似二维”近似成立；
  - AMED：用小型网络估计中值点 s_n，以极低蒸馏成本换取低 NFE 精度。

代码在线性 ODE 上对比 Euler / Heun / AMED（理想均值方向）的 NFE-误差曲线，
并验证积分中值定理在二维向量场上失效、采样轨迹近似落在二维子空间。

参考：苏剑林《生成扩散模型漫谈（二十一）：中值定理加速ODE采样》
      https://spaces.ac.cn/archives/9881

运行：python ch05_10_amed_solver.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.linalg import expm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def make_problem(d=8):
    """构造线性扩散 ODE：dx/dt = A x，A 对称负定，谱跨度较大。"""
    eig = -np.logspace(0, 1, d)          # -1 ... -10，显式格式在常用步数下稳定
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    A = Q @ np.diag(eig) @ Q.T
    x0 = rng.normal(size=d)
    return A, x0


def solve(method, A, x0, N):
    """A x 作为速度场；返回终点与函数调用次数 NFE。"""
    d = len(x0)
    dt = 1.0 / N
    x = x0.copy()
    if method == 'euler':
        for _ in range(N):
            x = x + dt * (A @ x)
        return x, N
    if method == 'heun':
        for _ in range(N):
            k1 = A @ x
            pred = x + dt * k1
            k2 = A @ pred
            x = x + 0.5 * dt * (k1 + k2)
        return x, 2 * N
    if method == 'amed':
        # 理想 AMED：用区间上的精确平均方向（等价于 g_phi 完美估计）
        for _ in range(N):
            mean_dir = (expm(A * dt) - np.eye(d)) @ x / dt
            x = x + dt * mean_dir
        return x, N
    raise ValueError(method)


def main():
    A, x0 = make_problem()
    exact = expm(A) @ x0

    nfes = [4, 6, 8, 10, 12, 16, 24]
    err = {'euler': [], 'heun': [], 'amed': []}
    for nfe in nfes:
        for method in err:
            N = nfe // 2 if method == 'heun' else nfe
            out, used = solve(method, A, x0, N)
            err[method].append((used, np.linalg.norm(out - exact) / np.linalg.norm(exact)))

    # ---------- 积分中值定理在二维失效 ----------
    ts = np.linspace(0, 1, 200001)
    v = np.stack([np.cos(2 * np.pi * ts), np.sin(2 * np.pi * ts)], axis=1)
    # getattr 的默认值会被提前求值，新版 NumPy 中 np.trapz 已移除，需惰性回退
    trapz = getattr(np, 'trapezoid', None)
    if trapz is None:
        trapz = np.trapz
    mean_v = trapz(v, ts, axis=0)     # 精确为 0
    residual = np.min(np.linalg.norm(v - mean_v, axis=1))
    print(f'二维向量场：区间平均方向 = {mean_v}，'
          f'min_s ||mean - v(s)|| = {residual:.4f}（中值定理失效）')

    # ---------- 轨迹 PCA：二维子空间解释大部分方差 ----------
    tgrid = np.linspace(0, 1, 400)
    traj = np.stack([expm(A * t) @ x0 for t in tgrid])
    traj_centered = traj - traj.mean(0)
    s = np.linalg.svd(traj_centered, compute_uv=False)
    var_ratio = np.cumsum(s ** 2) / np.sum(s ** 2)
    print(f'轨迹 PCA：top1 解释 {var_ratio[0]:.4f}，top2 解释 {var_ratio[1]:.4f}')

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    for method, marker, label in [('euler', 'o-', 'Euler / DDIM（1 阶）'),
                                  ('heun', 's--', 'Heun（2 阶）'),
                                  ('amed', '^-', 'AMED 理想均值（1 阶 + 定制方向）')]:
        xs = [p[0] for p in err[method]]
        ys = [p[1] for p in err[method]]
        ax.loglog(xs, ys, marker, label=label, ms=4)
    ax.set_xlabel('NFE（速度场调用次数）')
    ax.set_ylabel('终点相对误差')
    ax.set_title('同 NFE 下，定制中值方向精度最高')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.plot(np.arange(1, len(var_ratio) + 1), var_ratio, 'o-', ms=3)
    ax.axhline(1.0, color='gray', ls=':')
    ax.set_xlabel('主成分个数')
    ax.set_ylabel('累计方差解释比例')
    ax.set_title('扩散 ODE 轨迹近似落在二维子空间')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_10_amed_solver.png', dpi=150)

    print('NFE\tEuler\tHeun\tAMED')
    for i, nfe in enumerate(nfes):
        print(f'{nfe}\t{err["euler"][i][1]:.3e}\t{err["heun"][i][1]:.3e}\t{err["amed"][i][1]:.3e}')
    print('已保存 fig_05_10_amed_solver.png')


if __name__ == '__main__':
    main()
