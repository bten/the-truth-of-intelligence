# -*- coding: utf-8 -*-
"""
让炼丹更科学一些（四）：新恒等式，新学习率
  - 加权恒等式：q_T = (1/w_{1:T}) sum_t w_t q_t
        + sum_{k=1}^{T-1} (1/w_{k+1:T} - 1/w_{k:T}) sum_{t=k}^{T} w_t (q_t - q_k)
  - 终点界：E[L(theta_T)-L(theta*)]
        <= ||theta_1-theta*||^2/(2 eta_{1:T})
           + G^2/2 sum_t eta_t^2 / eta_{min(t+1,T):T}
  - 线性衰减 eta_t = alpha(1-t/(T+1)) 使上界变成 O(1/sqrt(T))；
    常数学习率的上界则含 sum 1/(T-t) ~ ln T 的因子。
  - 变分法：最小化 c/S_0 + ∫ (dS/dt)^2/S dt 给出 S_t ∝ (1-t/T)^2，
    即 eta_t = -dS/dt ∝ (1-t/T)。

参考：苏剑林《让炼丹更科学一些（四）：新恒等式，新学习率》
      https://spaces.ac.cn/archives/11494

运行：python ch06_linear_decay_identity.py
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

D = 20
DATA_R = 0.8
R0 = 1.0


def sample(rng):
    v = rng.normal(size=D)
    v /= np.linalg.norm(v)
    return DATA_R * rng.random() ** (1.0 / D) * v


def make_eta(kind, T, c):
    if kind == 'const':
        return lambda t: c / np.sqrt(T)
    if kind == 'invsqrt':
        return lambda t: c / np.sqrt(t)
    if kind == 'linear':
        return lambda t: c / np.sqrt(T) * (1 - t / (T + 1))
    raise ValueError(kind)


def run(kind, T, c, seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=D)
    theta *= R0 / np.linalg.norm(theta)
    data = np.stack([sample(rng) for _ in range(T)])
    data -= data.mean(axis=0)

    eta_fn = make_eta(kind, T, c)
    etas, G2, gap = [], 0.0, 0.0
    for t in range(1, T + 1):
        x = data[t - 1]
        g = theta - x
        eta = eta_fn(t)
        etas.append(eta)
        G2 = max(G2, np.sum(g ** 2))
        theta = theta - eta * g
        gap = 0.5 * np.sum(theta ** 2)      # 总体期望间隙，theta*=0
    return gap, np.array(etas), G2


def sharp_bound(etas, G2, R=R0):
    T = len(etas)
    s = np.concatenate([np.cumsum(etas[::-1])[::-1], [0.0]])   # s[t-1]=eta_{t:T}
    tail = np.sum(etas[:-1] ** 2 / s[1:T]) + etas[-1]
    return R ** 2 / (2 * s[0]) + G2 / 2 * tail


def main():
    # ---------- 1. 加权恒等式数值核对 ----------
    rng = np.random.default_rng(0)
    T = 100
    w = rng.random(T) + 0.1
    q = rng.random(T)
    wT = np.cumsum(w[::-1])[::-1]
    rhs = np.sum(w * q) / wT[0]
    for k in range(T - 1):
        rhs += (1 / wT[k + 1] - 1 / wT[k]) * np.sum(w[k:] * (q[k:] - q[k]))
    print(f'加权恒等式误差：{abs(q[-1] - rhs):.2e}')

    # ---------- 2. 三种策略（各自网格选最优常数） ----------
    T_list = [200, 500, 1000, 2000, 5000, 10000, 20000]
    grid = [0.05, 0.1, 0.2, 0.35, 0.55, 0.8, 1.2]
    seeds = range(3)

    curves = {'const': [], 'invsqrt': [], 'linear': []}
    bounds = {'const': [], 'linear': []}
    chosen = {'const': [], 'invsqrt': [], 'linear': []}

    for T in T_list:
        for kind in curves:
            best = (np.inf, None)
            for c in grid:
                vals = [run(kind, T, c, s)[0] for s in seeds]
                if np.mean(vals) < best[0]:
                    best = (np.mean(vals), c)
            curves[kind].append(best[0])
            chosen[kind].append(best[1])
            if kind in bounds:
                _, etas, G2 = run(kind, T, best[1], 0)
                bounds[kind].append(sharp_bound(etas, G2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    arrT = np.array(T_list)

    ax = axes[0]
    ax.loglog(T_list, curves['const'], 's-', label=r'常数 $\eta$')
    ax.loglog(T_list, curves['invsqrt'], '^-', label=r'$\eta_t=\alpha/\sqrt{t}$')
    ax.loglog(T_list, curves['linear'], 'o-', label='线性衰减')
    ref = curves['linear'][0] * np.sqrt(T_list[0] / arrT)
    ax.loglog(T_list, ref, 'k--', lw=1, label=r'参考斜率 $T^{-1/2}$')
    ax.set_xlabel('训练步数 T')
    ax.set_ylabel('终点损失间隙')
    ax.set_title('实测终点间隙（各策略取最优常数）')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(T_list, bounds['const'], 's--', label='常数学习率的上界')
    ax.loglog(T_list, bounds['linear'], 'o--', label='线性衰减的上界')
    ax.loglog(T_list, bounds['linear'][0] * np.sqrt(arrT[0] / arrT),
              'k:', lw=1, label=r'$T^{-1/2}$')
    ax.set_xlabel('训练步数 T')
    ax.set_ylabel('定理右端')
    ax.set_title('线性衰减的终点上界整体更低')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_linear_decay.png', dpi=150)

    print('T\t常数\t1/sqrt(t)\t线性衰减\t常数上界\t线性上界\tc(线性)')
    for i, T in enumerate(T_list):
        print(f'{T}\t{curves["const"][i]:.3e}\t{curves["invsqrt"][i]:.3e}\t'
              f'{curves["linear"][i]:.3e}\t{bounds["const"][i]:.3e}\t'
              f'{bounds["linear"][i]:.3e}\t{chosen["linear"][i]:.2f}')

    # ---------- 3. 变分法：最优 S_t ∝ (1-t/T)^2 => eta_t ∝ (1-t/T) ----------
    ts = np.linspace(0, 1, 200)
    S = (1 - ts) ** 2
    eta = -np.gradient(S, ts)
    ratio = eta[:-1] / (1 - ts[:-1])
    print(f'变分解 eta_t/(1-t/T) 的变异系数：{np.std(ratio) / np.mean(ratio):.2e}')
    print('已保存 fig_05_06_linear_decay.png')


if __name__ == '__main__':
    main()
