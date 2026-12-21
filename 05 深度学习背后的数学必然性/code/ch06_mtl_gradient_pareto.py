# -*- coding: utf-8 -*-
"""
多任务学习漫谈（二）：行梯度之事

参考：苏剑林《多任务学习漫谈（二）：行梯度之事》
      https://spaces.ac.cn/archives/8896

把"每个任务都不变差"写成对更新方向 u（Delta theta = -eta u）的约束：
      <g_i, u> >= 0,  i = 1..n.
为求唯一解，加上正则项并把"所有约束都要满足"写成"最坏的那个也要满足"：
      max_u min_i <g_i, u> - 1/2 ||u||^2.
由 Minimax 定理交换次序，问题等价于
      min_{alpha in P_n} 1/2 || sum_i alpha_i g_i ||^2,
即：在 g_1..g_n 的凸包中找**模长最小**的点 u*，它就是更新的方向。
n = 2 时它退化为"三角形的高"，且 u = g_1/||g_1|| + g_2/||g_2|| 也满足约束；
n > 2 时用 Frank-Wolfe 迭代。

运行：python ch06_mtl_gradient_pareto.py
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


def min_norm_point(G, iters=200):
    """Frank-Wolfe：在凸包 conv{g_i} 中找模长最小的点，返回 (u, alpha, 历史)。"""
    n = G.shape[0]
    alpha = np.ones(n) / n
    u = alpha @ G
    hist = [u.copy()]
    for _ in range(iters):
        tau = int(np.argmin(G @ u))                    # 线性化后的下降方向 e_tau
        d = G[tau] - u
        nd = d @ d
        gamma = 0.0 if nd < 1e-18 else np.clip(-(u @ d) / nd, 0.0, 1.0)
        alpha = (1 - gamma) * alpha
        alpha[tau] += gamma
        u = (1 - gamma) * u + gamma * G[tau]
        hist.append(u.copy())
    return u, alpha, np.array(hist)


def brute_min_norm(G, n=700):
    """在 3 个任务的单纯形上暴力搜索，用于核验 Frank-Wolfe。"""
    x = np.linspace(0, 1, n)
    X1, X2 = np.meshgrid(x, x, indexing='ij')
    X3 = 1 - X1 - X2
    mask = X3 >= 0
    A = np.stack([X1[mask], X2[mask], X3[mask]], axis=1)
    U = A @ G
    return U[np.argmin(np.sum(U ** 2, axis=1))]


def demo_quadratic(trials=40, steps=100, eta=0.02, seed=0):
    """
    随机二维二次任务（各向异性 + 量级失衡）：统计两种更新下"某任务损失上升"的步数占比。
    """
    rng = np.random.default_rng(seed)
    frac_eq, frac_par = [], []
    for _ in range(trials):
        h = np.exp(rng.uniform(np.log(0.05), np.log(5.0), size=(2, 2)))
        H = [np.diag(h[0]), np.diag(h[1])]
        opt = [rng.uniform(-8, 8, size=2), rng.uniform(-8, 8, size=2)]
        th_eq = rng.uniform(-2, 2, size=2)
        th_par = th_eq.copy()
        bad_eq = bad_par = 0
        for _ in range(steps):
            G = np.array([H[0] @ (th_eq - opt[0]), H[1] @ (th_eq - opt[1])])
            u = G[0] + G[1]
            bad_eq += int(np.any(G @ u < 0))
            th_eq = th_eq - eta * u
            Gp = np.array([H[0] @ (th_par - opt[0]), H[1] @ (th_par - opt[1])])
            up, _, _ = min_norm_point(Gp, iters=40)
            bad_par += int(np.any(Gp @ up < 0))
            th_par = th_par - eta * up
        frac_eq.append(bad_eq / steps)
        frac_par.append(bad_par / steps)
    return float(np.mean(frac_eq)), float(np.mean(frac_par))


def main():
    # ---- 1. 三个互相冲突的梯度 ----
    ang = np.array([0.0, 100.0, 160.0]) * np.pi / 180.0
    G = np.stack([np.array([np.cos(t), np.sin(t)]) for t in ang])

    u_naive = G.sum(axis=0)
    inner_naive = G @ u_naive                         # 损失变化 ~ -eta*<g_i,u>
    u_star, alpha, hist = min_norm_point(G)
    inner_star = G @ u_star
    print(f'[等权] <g_i, u> = {np.round(inner_naive, 4)}，'
          f'有 {int(np.sum(inner_naive < 0))}/3 个任务的损失会上升')
    print(f'[Pareto] 最小模长点 u* = {np.round(u_star, 4)}，alpha = {np.round(alpha, 4)}，'
          f'<g_i, u*> = {np.round(inner_star, 4)}（全部 >= 0）')
    print(f'         ||u_naive|| = {np.linalg.norm(u_naive):.4f}，||u*|| = {np.linalg.norm(u_star):.4f}')

    u_brute = brute_min_norm(G)
    print(f'[核验] 单纯形暴力搜索最小模长点 {np.round(u_brute, 4)}，'
          f'与 Frank-Wolfe 的差 {np.linalg.norm(u_brute - u_star):.2e}')

    # ---- 2. n=2 时"归一化相加"自动满足约束 ----
    g1, g2 = np.array([1.0, 0.0]), np.array([-0.6, 0.8])
    u2 = g1 / np.linalg.norm(g1) + g2 / np.linalg.norm(g2)
    print(f'[双任务] u = g1/||g1|| + g2/||g2|| = {np.round(u2, 4)}，'
          f'<g1,u> = {g1 @ u2:.4f}，<g2,u> = {g2 @ u2:.4f}（均 >= 0）')

    # ---- 3. 真实二次目标上的对比 ----
    frac_eq, frac_par = demo_quadratic()
    print(f'[二次目标] 40 组随机任务各 100 步，"某任务损失上升"的步数占比：'
          f'等权 {frac_eq * 100:.1f}%，Pareto {frac_par * 100:.1f}%')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    for i, g in enumerate(G):
        ax.arrow(0, 0, g[0], g[1], head_width=0.045, color=f'C{i}', length_includes_head=True)
        ax.text(1.08 * g[0] + 0.04, 1.08 * g[1], rf'$g_{i + 1}$', fontsize=11, color=f'C{i}')
    # 凸包与最小模长点
    hull = np.array([G[0], G[1], G[2], G[0]])
    ax.plot(hull[:, 0], hull[:, 1], 'k-', lw=1, alpha=0.6, label='凸包 $\\mathrm{conv}\\{g_i\\}$')
    ax.fill(hull[:, 0], hull[:, 1], color='gray', alpha=0.12)
    ax.arrow(0, 0, u_naive[0], u_naive[1], head_width=0.045, color='crimson', ls='--',
             length_includes_head=True, label=r'等权 $\sum g_i$')
    ax.arrow(0, 0, u_star[0], u_star[1], head_width=0.045, color='black',
             length_includes_head=True, label=r'Pareto $u^*$')
    ax.plot([u_star[0], G[1][0]], [u_star[1], G[1][1]], 'k:', lw=1)
    ax.set_aspect('equal')
    ax.set_xlim(-1.8, 2.6)
    ax.set_ylim(-1.6, 1.9)
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)
    ax.set_title('凸包中离原点最近的点 = 帕累托更新方向')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.semilogy(np.linalg.norm(hist, axis=1), lw=1.6, color='steelblue', label=r'$\|u_k\|$')
    ax.axhline(np.linalg.norm(u_star), color='crimson', ls='--', lw=1,
               label=r'$\|u^*\|$（暴力搜索）')
    ax.set_xlabel('Frank-Wolfe 迭代步')
    ax.set_ylabel(r'更新方向模长')
    ax.set_yticks([0.2, 0.3, 0.4])
    ax.set_yticklabels(['0.2', '0.3', '0.4'])
    ax.set_title('Frank-Wolfe 单调逼近最小模长点')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_mtl_gradient_pareto.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_mtl_gradient_pareto.png')


if __name__ == '__main__':
    main()
