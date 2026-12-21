# -*- coding: utf-8 -*-
"""
指数梯度下降 + 元学习 = 自适应学习率

参考：苏剑林《指数梯度下降 + 元学习 = 自适应学习率》
      https://spaces.ac.cn/archives/8968

三条要核验的数学事实：
  1) 乘性更新 theta <- theta * exp(-eta*g) 正是"线性目标 + KL 近端"的精确解：
         theta_{t+1} = argmin_{theta in Delta}  eta*<g, theta> + KL(theta || theta_t)
     其一阶条件为 log(theta_i/theta_{t,i}) + eta*g_i + const = 0，
     即 theta_{t+1,i} ∝ theta_{t,i} exp(-eta*g_i)（自动落在单纯形上，无需投影）。
  2) 元学习调学习率：令 theta_{t+1} = theta_t - eta*nu_{t+1}*g_t，且 nu 本身用指数梯度下降，
     可得 nu_{t+1} = nu_t * exp(gamma * g_{t-1} * g_t)，
     初始化为全 1 时闭式解 nu_t = exp(gamma * sum_k g_{k-1}*g_k)。
     含义：相邻两步梯度同号 -> 放大该分量的学习率；异号 -> 缩小。

运行：python ch06_eg_mirror_lr.py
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


def kl_forward(theta, theta_t):
    """KL(theta || theta_t)，两者都在单纯形上（和相等），故只需相对熵部分。"""
    m = theta > 0
    return np.sum(theta[m] * np.log(theta[m] / theta_t[m]))


def egd_closed_form(g, theta_t, eta):
    """式(2)：theta * exp(-eta*g) 再归一化。"""
    w = theta_t * np.exp(-eta * g)
    return w / w.sum()


def grid_argmin(g, theta_t, eta, n=500):
    """在 3 维单纯形上暴力搜索式(1) 的最优解，用于核验闭式解。"""
    xs = np.linspace(0.0, 1.0, n)
    X1, X2 = np.meshgrid(xs, xs, indexing='ij')
    X3 = 1.0 - X1 - X2
    mask = X3 >= 0
    T = np.stack([X1[mask], X2[mask], X3[mask]], axis=1)
    obj = eta * (T @ g) + np.array([kl_forward(t, theta_t) for t in T])
    return T[np.argmin(obj)], obj.min()


def project_simplex(v):
    """欧氏投影到单纯形（用于对照的"普通投影梯度下降"）。"""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1)
    cond = u - css / ind > 0
    rho = ind[cond][-1]
    theta = css[cond][-1] / rho
    return np.maximum(v - theta, 0)


def egd_linear_program(c, T=200, eta=2.0):
    """最小化 -c·theta（线性目标），比较指数梯度下降与欧氏投影梯度下降。"""
    d = c.size
    theta_e = np.ones(d) / d
    theta_p = np.ones(d) / d
    hist_e, hist_p = [theta_e.copy()], [theta_p.copy()]
    for _ in range(T):
        theta_e = egd_closed_form(-c, theta_e, eta)      # 目标梯度为 -c
        theta_p = project_simplex(theta_p + eta * c)     # 欧氏投影梯度
        hist_e.append(theta_e.copy())
        hist_p.append(theta_p.copy())
    return np.array(hist_e), np.array(hist_p)


def meta_lr_recursion(grads, gamma=0.05, eta=0.1):
    """式(10)：nu_{t+1} = nu_t * exp(gamma*g_{t-1}*g_t)，theta 用 eta*nu 更新。"""
    tau, d = grads.shape
    nu = np.ones(d)
    hist = [nu.copy()]
    for t in range(1, tau):
        nu = nu * np.exp(gamma * grads[t - 1] * grads[t])
        hist.append(nu.copy())
    return np.array(hist)


def main():
    rng = np.random.default_rng(0)

    # ---- 1. 闭式解 = KL 近端问题的精确解 ----
    g = np.array([0.8, -1.3, 0.4])
    theta_t = np.array([0.5, 0.3, 0.2])
    eta = 1.5
    closed = egd_closed_form(g, theta_t, eta)
    brute, brute_obj = grid_argmin(g, theta_t, eta)
    obj_closed = eta * closed @ g + kl_forward(closed, theta_t)
    print(f'[KL 近端] 闭式解 {np.round(closed, 4)}，网格最优 {np.round(brute, 4)}，'
          f'目标值差 {obj_closed - brute_obj:+.2e}（网格分辨率误差），L1 距离 {np.abs(closed-brute).sum():.3e}')

    # ---- 2. 单纯形线性规划：EGD vs 欧氏投影梯度 ----
    c = np.array([1.0, 0.55, -0.2])
    he, hp = egd_linear_program(c, T=200, eta=2.0)
    f_e, f_p = -c @ he[-1], -c @ hp[-1]
    f_opt = -c.max()
    print(f'[线性规划] 最优值 {-f_opt:.6f}；EGD 200 步 {f_e:.6f}，欧氏投影梯度 {f_p:.6f}，'
          f'EGD 端点 {np.round(he[-1], 4)}')

    # ---- 3. 元学习学习率：闭式 nu_t = exp(gamma*sum g_{k-1}g_k) ----
    tau, d = 400, 3
    H = np.diag([0.5, 2.0, 8.0])
    theta = np.array([1.5, -1.0, 0.8])
    grads, hist_th = [], [theta.copy()]
    for t in range(tau):
        gt = H @ theta + 0.05 * rng.normal(size=d)     # 带噪梯度
        grads.append(gt)
        nu = np.exp(0.05 * np.sum([grads[k - 1] * grads[k] for k in range(1, len(grads))], axis=0)) \
            if len(grads) > 1 else np.ones(d)
        theta = theta - 0.1 * nu * gt
        hist_th.append(theta.copy())
    grads = np.array(grads)
    nu_rec = meta_lr_recursion(grads, gamma=0.05)
    nu_closed = np.exp(0.05 * np.cumsum(grads[:-1] * grads[1:], axis=0))
    rel = np.abs(nu_rec[1:] - nu_closed) / nu_closed
    print(f'\n[元学习] nu 递推与闭式的最大相对误差 {rel.max():.3e}；'
          f'末步 nu = {np.round(nu_closed[-1], 3)}')

    # 同号 vs 交替符号：决定"放大"还是"缩小"
    g_same = np.array([[1.0, 1.0]] * 200)
    g_alt = np.array([[1.0, 1.0] if t % 2 == 0 else [-1.0, -1.0] for t in range(200)])
    nu_s = meta_lr_recursion(g_same, gamma=0.05)[-1]
    nu_a = meta_lr_recursion(g_alt, gamma=0.05)[-1]
    print(f'          同号梯度 200 步后 nu = {nu_s[0]:.3f}（放大 {nu_s[0]:.1f} 倍），'
          f'交替符号 nu = {nu_a[0]:.3e}（缩到 0）')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    ax = axes[0]
    grid = np.linspace(0, 1, 200)
    G1, G2 = np.meshgrid(grid, grid)
    G3 = 1 - G1 - G2
    ok = G3 >= 0
    obj = np.full_like(G1, np.nan)
    obj[ok] = np.array([kl_forward(np.array([a, b, 1 - a - b]), theta_t) + eta * (g @ np.array([a, b, 1 - a - b]))
                        for a, b in zip(G1[ok], G2[ok])])
    cs = ax.contourf(G1, G2, obj, levels=20, cmap='Blues_r', alpha=0.8)
    ax.plot(he[:, 0], he[:, 1], 'o-', ms=2.5, lw=1.2, color='crimson', label='指数梯度下降（乘性）')
    ax.plot(hp[:, 0], hp[:, 1], 's-', ms=2.0, lw=1.0, color='darkgreen', label='欧氏投影梯度')
    ax.set_xlabel(r'$\theta_1$')
    ax.set_ylabel(r'$\theta_2$')
    ax.set_title('单纯形上的两条路径：KL 近端 vs 欧氏近端')
    ax.legend(fontsize=8, loc='upper right')
    plt.colorbar(cs, ax=ax, label='目标值')

    ax = axes[1]
    nu_same = meta_lr_recursion(np.ones((200, 1)), gamma=0.05)[:, 0]
    nu_alt = meta_lr_recursion(np.array([[1.0] if t % 2 == 0 else [-1.0] for t in range(200)]),
                               gamma=0.05)[:, 0]
    ax.semilogy(np.arange(len(nu_same)), nu_same, lw=1.8, color='crimson',
                label=r'相邻梯度同号：$\nu_t$ 指数放大')
    ax.semilogy(np.arange(len(nu_alt)), nu_alt, lw=1.8, color='steelblue',
                label=r'相邻梯度反号：$\nu_t$ 指数缩小')
    ax.axhline(1.0, color='k', ls=':', lw=1, label=r'$\nu_0=1$')
    ax.set_xlabel('步数 t')
    ax.set_ylabel(r'$\nu_t$')
    ax.set_yticks([1e-5, 1e-3, 1e-1, 1e1, 1e3, 1e5])
    ax.set_yticklabels(['1e-5', '1e-3', '1e-1', '1e1', '1e3', '1e5'])
    ax.set_title(r'闭式 $\nu_t=\exp(\gamma\sum g_{k-1}\odot g_k)$：符号一致才放大')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_eg_mirror_lr.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_eg_mirror_lr.png')


if __name__ == '__main__':
    main()
