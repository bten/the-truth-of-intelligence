# -*- coding: utf-8 -*-
"""
多任务学习漫谈（三）：分主次之序

参考：苏剑林《多任务学习漫谈（三）：分主次之序》
      https://spaces.ac.cn/archives/8907

主次型：L0 是主任务（越小越好），L1..Ln 是辅任务（只要不上升）。
写成对更新方向的约束优化：
      max_u <u, g0> - 1/2||u||^2   s.t.  <u, g_i> >= 0, i = 1..n.
拉格朗日乘子把约束吸收进目标（min-max 与带约束 max 等价），再由 Minimax 定理交换次序：
      min_{lambda_i >= 0} 1/2 || g0 + sum_i lambda_i g_i ||^2.
n = 1 时有解析解（把 g0 投影到半空间 {v: <v,g1> >= 0}）：
      u = g0 + gamma*g1,  gamma = relu(-<g0,g1>)/||g1||^2,
于是 <u,g1> = max(<g0,g1>, 0) >= 0，辅任务不会上升。
把 L2 正则 1/2||theta||^2 当辅任务（g1 = theta）就得到**不用调系数的自适应权重衰减**：
      gamma = relu(-<g, theta>) / ||theta||^2.

运行：python ch06_mtl_primary_secondary.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

MAIN_OPT = np.array([3.0, 0.0])
AUX_OPT = np.array([0.0, 3.0])


def gamma_closed(g0, g1):
    """n=1 的解析解：gamma = relu(-<g0,g1>)/||g1||^2。"""
    return max(-float(g0 @ g1), 0.0) / float(g1 @ g1)


def project_halfspace(g0, g1):
    """主次型的更新方向：把 g0 投影到 {v : <v,g1> >= 0}。"""
    gam = gamma_closed(g0, g1)
    return g0 + gam * g1, gam


def run(mode, steps=800, eta=0.02):
    th = np.array([0.2, 0.3])
    los, first_order = [], []
    for _ in range(steps):
        g0 = th - MAIN_OPT
        g1 = th - AUX_OPT
        if mode == 'equal':
            u = g0 + g1
        else:
            u, _ = project_halfspace(g0, g1)
        first_order.append(u @ g1)
        th = th - eta * u
        los.append([0.5 * np.sum((th - MAIN_OPT) ** 2), 0.5 * np.sum((th - AUX_OPT) ** 2)])
    return np.array(los), np.array(first_order)


def main():
    g0 = np.array([1.0, 0.3])
    g1 = np.array([-0.8, 0.6])

    # ---- 1. 闭式 gamma 与网格搜索一致 ----
    gam = gamma_closed(g0, g1)
    gs = np.linspace(0, 5, 500001)
    vals = np.array([np.sum((g0 + s * g1) ** 2) for s in gs])
    print(f'[解析解] gamma = relu(-<g0,g1>)/||g1||^2 = {gam:.6f}；'
          f'网格最优 gamma = {gs[np.argmin(vals)]:.6f}')
    u = g0 + gam * g1
    print(f'[约束] u = g0 + gamma*g1 = {np.round(u, 4)}，<u,g1> = {u @ g1:.3e}（有效约束时取 0）')
    print(f'[主任务] <u,g0> = {u @ g0:.4f} < ||g0||^2 = {g0 @ g0:.4f}'
          f'（投影把主方向从 {np.linalg.norm(g0):.3f} 削到 {np.linalg.norm(u):.3f}）')

    # 两任务梯度不冲突时 gamma = 0，退化为普通梯度下降
    print(f'[不冲突] 本例 <g0,g1> = {g0 @ g1:.3f} < 0 才需要修正；'
          f'换成 g1 = (2,1)（<g0,g1> = {g0 @ np.array([2.0, 1.0]):.3f} > 0）则 '
          f'gamma = {gamma_closed(g0, np.array([2.0, 1.0])):.4f}')

    # ---- 2. 轨迹对比 ----
    le, fe = run('equal')
    lp, fp = run('sec')
    print(f'[一阶判据] min_t <u_t, g1_t>：等权 {fe.min():+.4f}（会抬高辅任务），'
          f'主次型 {fp.min():+.1e}（恒 >= 0）')
    l1_init = 0.5 * np.sum((np.array([0.2, 0.3]) - AUX_OPT) ** 2)
    print(f'[轨迹] 主任务终点损失：等权 {le[-1, 0]:.4f}，主次型 {lp[-1, 0]:.4f}')
    print(f'       辅任务：初始 {l1_init:.4f} -> 等权 {le[-1, 1]:.4f}（被拖去折中），'
          f'主次型 {lp[-1, 1]:.4f}（基本持平）')

    # ---- 3. 权重衰减：把 ||theta||^2/2 当辅任务 ----
    th = np.array([1.0, 2.0])
    g_neg = np.array([-0.4, 0.1])          # <g,theta> = -0.2 < 0：梯度在"放大"参数
    g_pos = np.array([0.4, 0.1])           # <g,theta> = 0.6 > 0：梯度本就在缩小参数
    print(f'[权重衰减] theta=(1,2)，g=(-0.4,0.1)：<g,theta> = {g_neg @ th:.2f} < 0，'
          f'gamma = relu(-<g,theta>)/||theta||^2 = {gamma_closed(g_neg, th):.4f}（自适应衰减系数）')
    print(f'           若 g=(0.4,0.1)：<g,theta> = {g_pos @ th:.2f} > 0，gamma = '
          f'{gamma_closed(g_pos, th):.4f}，不再额外衰减')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    ax = axes[0]
    xx, yy = np.meshgrid(np.linspace(-1, 4, 200), np.linspace(-1, 4, 200))
    Z = 0.5 * ((xx - MAIN_OPT[0]) ** 2 + (yy - MAIN_OPT[1]) ** 2)
    cs = ax.contourf(xx, yy, Z, levels=18, cmap='Blues', alpha=0.75)
    ax.contour(xx, yy, Z, levels=8, colors='white', linewidths=0.6)
    plt.colorbar(cs, ax=ax, label='主任务损失 $L_0$')
    # 两条轨迹
    for mode, name, col, ls in [('equal', '等权 $g_0+g_1$', 'crimson', '--'),
                                ('sec', '主次型（投影）', 'darkgreen', '-')]:
        th = np.array([0.2, 0.3])
        path = [th.copy()]
        for _ in range(800):
            g0 = th - MAIN_OPT
            g1 = th - AUX_OPT
            u = g0 + g1 if mode == 'equal' else project_halfspace(g0, g1)[0]
            th = th - 0.02 * u
            path.append(th.copy())
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], ls, color=col, lw=1.6, label=name)
    ax.plot(*MAIN_OPT, 'k*', ms=13, label='主任务最优点')
    ax.plot(*AUX_OPT, 'ks', ms=7, label='辅任务最优点')
    ax.set_xlabel(r'$\theta_1$')
    ax.set_ylabel(r'$\theta_2$')
    ax.set_title('主次型：只走"不抬高辅任务"的方向')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_aspect('equal')

    ax = axes[1]
    ax.semilogy(le[:, 0], color='crimson', ls='--', lw=1.5, label=r'$L_0$（等权）')
    ax.semilogy(lp[:, 0], color='darkgreen', lw=1.6, label=r'$L_0$（主次型）')
    ax.semilogy(le[:, 1], color='crimson', ls=':', lw=1.2, label=r'$L_1$（等权）')
    ax.semilogy(lp[:, 1], color='darkgreen', ls=':', lw=1.2, label=r'$L_1$（主次型）')
    ax.set_xlabel('步数')
    ax.set_ylabel('损失（对数）')
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0, 1e2])
    ax.set_yticklabels(['1e-6', '1e-4', '1e-2', '1', '1e2'])
    ax.set_title('等权会把辅任务一起拖下水；主次型只约束"不许上升"')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_mtl_primary_secondary.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_mtl_primary_secondary.png')


if __name__ == '__main__':
    main()
