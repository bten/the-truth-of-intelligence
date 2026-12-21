# -*- coding: utf-8 -*-
"""
多任务学习漫谈（一）：以损失之名

参考：苏剑林《多任务学习漫谈（一）：以损失之名》
      https://spaces.ac.cn/archives/8870

从 L = sum_i alpha_i L_i 出发，依次收紧两条"不该改变优化结果"的对称性：
  缩放不变：任务损失乘常数不应改变梯度方向  =>  alpha_i ∝ 1/L_i
  平移不变：任务损失加常数不应改变梯度方向  =>  alpha_i ∝ 1/||grad L_i||
后者给出
      L = sum_i L_i / ||grad_theta L_i||_{sg}  =>  grad L = sum_i grad L_i / ||grad L_i||，
即"梯度归一化后再相加"。

另一个副产品：用 stop_gradient 的 1/L_i 加权等价于
      grad L = sum_i grad L_i / L_i = grad sum_i log L_i，
而 sum_i log L_i = n log (prod_i L_i)^{1/n}，所以它在梯度上等于**几何平均**。
把"平均"推广成广义平均 L^(gamma) = (mean_i L_i^gamma)^{1/gamma}，
gamma=1 是代数平均、gamma=0 是几何平均、gamma -> +-inf 分别逼近 max/min。

运行：python ch06_mtl_loss_weights.py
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

A_OPT = np.array([2.0, 0.0])
B_OPT = np.array([0.0, 2.0])
THETA = np.array([0.9, 0.6])


def tasks(theta):
    """两个二次任务：L_i = 0.5*||theta - opt_i||^2。"""
    L1 = 0.5 * np.sum((theta - A_OPT) ** 2)
    L2 = 0.5 * np.sum((theta - B_OPT) ** 2)
    g1 = theta - A_OPT
    g2 = theta - B_OPT
    return np.array([L1, L2]), np.array([g1, g2])


def weighted_grad(L, G, mode):
    if mode == 'sum':                      # 等权：alpha_i = 1
        return G[0] + G[1]
    if mode == 'inv_loss':                 # alpha_i = 1/L_i（stop_gradient）
        return G[0] / L[0] + G[1] / L[1]
    if mode == 'inv_gnorm':                # alpha_i = 1/||grad L_i||
        return G[0] / np.linalg.norm(G[0]) + G[1] / np.linalg.norm(G[1])
    raise ValueError(mode)


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def gmean(L, gamma, n_iter=0):
    """广义平均 L^(gamma) = (mean L^gamma)^(1/gamma)，gamma=0 取几何平均。"""
    L = np.asarray(L, dtype=float)
    if abs(gamma) < 1e-8:
        return float(np.exp(np.mean(np.log(L))))
    return float(np.mean(L ** gamma) ** (1.0 / gamma))


def main():
    L, G = tasks(THETA)

    # ---- 1. 广义平均单调性与两端极限 ----
    gammas = np.array([-20, -5, -1, 0, 0.5, 1, 2, 5, 20])
    vals = np.array([gmean(L, g) for g in gammas])
    mono = np.all(np.diff(vals) > 0)
    print(f'[广义平均] L={L.round(3)}；gamma=-20..20 上单调递增？{mono}')
    print(f'           min={L.min():.3f}，几何={gmean(L,0):.3f}，代数={L.mean():.3f}，'
          f'max={L.max():.3f}；gamma=±20 时 {vals[0]:.3f} / {vals[-1]:.3f}')

    # ---- 2. 1/L 加权 ≡ 几何平均的梯度 ----
    g_log = G[0] / L[0] + G[1] / L[1]                        # grad sum log L_i
    eps = 1e-6
    g_geo2 = np.zeros(2)
    for k in range(2):
        e = np.zeros(2)
        e[k] = eps
        g_geo2[k] = (np.log(gmean(tasks(THETA + e)[0], 0)) -
                     np.log(gmean(tasks(THETA - e)[0], 0))) / (2 * eps)
    print(f'[等价梯度] cos(grad sum log L_i, grad log 几何平均) = {cos(g_log, g_geo2):.8f}')
    print(f'           1/L 加权向量 {np.round(g_log, 4)}，几何平均梯度 {np.round(g_geo2, 4)}')

    # ---- 3. 缩放不变 vs 平移不变 ----
    L_s = L * np.array([10.0, 1.0])
    G_s = G * np.array([[10.0], [1.0]])
    L_t = L + np.array([5.0, 7.0])                           # 加常数，梯度不变
    rows = {}
    for mode, name in [('sum', '等权求和'), ('inv_loss', '1/L 加权'), ('inv_gnorm', '1/||grad|| 加权')]:
        base = weighted_grad(L, G, mode)
        cs = cos(base, weighted_grad(L_s, G_s, mode))
        ct = cos(base, weighted_grad(L_t, G, mode))
        rows[name] = (cs, ct)
        print(f'[不变性] {name}: 缩放后 cos = {cs:.6f}，平移后 cos = {ct:.6f}')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    gs = np.linspace(-8, 8, 400)
    ys = [gmean(L, g) for g in gs]
    ax.plot(gs, ys, lw=2, color='steelblue', label=r'$L^{(\gamma)}$')
    for v, txt, c, dy in [(L.min(), r'$\min$（$\gamma\to-\infty$）', 'darkgreen', 0.02),
                          (gmean(L, 0), r'几何平均（$\gamma=0$）', 'darkorange', -0.055),
                          (L.mean(), r'代数平均（$\gamma=1$）', 'crimson', 0.018),
                          (L.max(), r'$\max$（$\gamma\to+\infty$）', 'purple', -0.055)]:
        ax.axhline(v, ls='--', lw=1, color=c)
        ax.text(2.2, v + dy, txt, fontsize=8, color=c)
    ax.set_ylim(0.72, 1.45)
    ax.set_xlabel(r'$\gamma$')
    ax.set_ylabel(r'$L^{(\gamma)}$')
    ax.set_title(r'广义平均随 $\gamma$ 单调：一个超参替代 $n$ 个权重')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.3)

    ax = axes[1]
    names = list(rows.keys())
    xpos = np.arange(len(names))
    cs_scale = [rows[n][0] for n in names]
    cs_trans = [rows[n][1] for n in names]
    ax.bar(xpos - 0.2, cs_scale, 0.4, label='任务损失缩放 10 倍', color='steelblue')
    ax.bar(xpos + 0.2, cs_trans, 0.4, label='任务损失加常数', color='darkorange')
    ax.axhline(1.0, color='k', ls=':', lw=1)
    ax.set_xticks(xpos)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('梯度方向余弦')
    ax.set_title('缩放不变人人有份；平移不变只有梯度模长加权做得到')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('fig_05_06_mtl_loss_weights.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_mtl_loss_weights.png')


if __name__ == '__main__':
    main()
