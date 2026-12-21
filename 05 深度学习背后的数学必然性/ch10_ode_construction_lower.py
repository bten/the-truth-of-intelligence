# -*- coding: utf-8 -*-
"""
构建 ODE 的一般步骤（下）：随便挑一条轨迹，让 v_theta 去追它对 t 的导数
  - 轨迹 x_t = phi_t(x0,x1)，满足 phi_0=x0, phi_1=x1；ODE 要求 dx_t/dt = d phi_t/dt
  - 但右端含 x0，不能直接用；于是回归 v_theta(x_t,t) ≈ d phi_t/dt
  - 关键恒等式：最优解 v*(x_t,t) = E[d phi_t/dt | x_t]
  - 验证：直线轨迹下 v*=E[x1-x0|x_t] 与高斯条件期望闭式一致；
          对任意测试函数，E[d phi_t/dt·grad phi] = E[v*·grad phi]；
          用 v* 积分 ODE，终点分布与 p1 的 W2 趋于 0

参考：苏剑林《生成扩散模型漫谈（十七）：构建ODE的一般步骤（下）》
      https://spaces.ac.cn/archives/9497

运行：python ch10_ode_construction_lower.py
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

MU1 = np.array([1.0, -0.5])
S1 = np.array([0.25, 0.64])          # p1 = N(MU1, diag(S1))；p0 = N(0, I)


def v_star(x, t):
    """直线轨迹下 v*(x_t,t)=E[x1-x0|x_t] 的闭式（对角高斯）。"""
    num = t * S1 - (1 - t)                 # Cov(x1-x0, x_t) 的对角
    den = (1 - t) ** 2 + t ** 2 * S1       # Var(x_t) 的对角
    return MU1 + num / den * (x - t * MU1)


def main():
    rng = np.random.default_rng(0)
    N = 1000000
    x0 = rng.normal(size=(N, 2))
    x1 = MU1 + np.sqrt(S1) * rng.normal(size=(N, 2))
    t0 = 0.5
    xt = (1 - t0) * x0 + t0 * x1

    # ---------- 1. 最小二乘回归出的 v 与条件期望闭式一致 ----------
    X = np.column_stack([np.ones(N), xt])
    W = np.linalg.lstsq(X, x1 - x0, rcond=None)[0]      # 两列输出
    pred = X @ W
    truth = v_star(xt, t0)
    rel = np.abs(pred - truth).max() / np.abs(truth).max()
    print('回归得到的 v 与 E[x1-x0|x_t] 的最大相对偏差：%.3e' % rel)
    print('  拟合常数项 %s，闭式 %s' % (np.round(W[0], 5), np.round(MU1 - t0 * MU1 * (t0 * S1 - (1 - t0)) / ((1 - t0) ** 2 + t0 ** 2 * S1), 5)))

    # ---------- 2. 测试函数恒等式 ----------
    def phi2(x):       # ||x||^2
        return (x ** 2).sum(1)

    def phi4(x):       # ||x||^4
        return ((x ** 2).sum(1)) ** 2

    def phig(x):       # exp(-||x||^2/2)
        return np.exp(-0.5 * (x ** 2).sum(1))

    def gradphi2(x):
        return 2 * x

    def gradphi4(x):
        return 4 * (x ** 2).sum(1)[:, None] * x

    def gradphig(x):
        return -phig(x)[:, None] * x

    dphi = x1 - x0
    for name, g, gp in [('||x||^2', phi2, gradphi2), ('||x||^4', phi4, gradphi4),
                        ('exp(-||x||^2/2)', phig, gradphig)]:
        a = (dphi * gp(xt)).sum(1)
        b = (v_star(xt, t0) * gp(xt)).sum(1)
        print('测试函数 %-16s：E[dphi/dt·grad]=%.6f，E[v*·grad]=%.6f，归一化残差 %.2e'
              % (name, a.mean(), b.mean(), abs((a - b).mean()) / np.abs(a).mean()))

    # ---------- 3. 用 v* 积分 ODE，检查终点分布 ----------
    def rk4(x, t, h, n):
        for _ in range(n):
            k1 = v_star(x, t)
            k2 = v_star(x + 0.5 * h * k1, t + 0.5 * h)
            k3 = v_star(x + 0.5 * h * k2, t + 0.5 * h)
            k4 = v_star(x + h * k3, t + h)
            x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            t = t + h
        return x

    z = rng.normal(size=(50000, 2))
    end = rk4(z, 0.0, 1.0 / 200, 200)
    w2 = np.sqrt(((end.mean(0) - MU1) ** 2).sum() + ((end.std(0) - np.sqrt(S1)) ** 2).sum())
    print('终点均值 %s（目标 %s），标准差 %s（目标 %s）'
          % (np.round(end.mean(0), 4), MU1, np.round(end.std(0), 4), np.round(np.sqrt(S1), 4)))
    print('W2(终点, p1) = %.4f' % w2)

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    grid = np.linspace(-3, 3, 200)
    for t, c in [(0.0, 'tab:blue'), (0.5, 'tab:green'), (1.0, 'tab:red')]:
        pts = (1 - t) * x0[:4000] + t * x1[:4000]
        ax.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.25, c=c, label='t=%.1f' % t)
    ax.set_title('直线轨迹：分布从 p0 连续变到 p1')
    ax.legend(fontsize=8, markerscale=4); ax.grid(alpha=0.3)

    ax = axes[1]
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 15), np.linspace(-2.5, 2.5, 15))
    gpts = np.column_stack([gx.ravel(), gy.ravel()])
    vv = v_star(gpts, 0.5)
    ax.quiver(gpts[:, 0], gpts[:, 1], vv[:, 0], vv[:, 1], color='tab:purple')
    ax.set_title('t=0.5 处的 v*(x)=E[x1-x0|x]')
    ax.set_aspect('equal'); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_10_ode_construction_lower.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
