# -*- coding: utf-8 -*-
"""
让炼丹更科学一些（二）：将结论推广到无界域
  - 不投影、不假设有界域，直接对恒等式求和得到
        sum_t eta_t E[L(theta_t)-L(phi)] <= ||theta_1-phi||^2/2 + G^2/2 sum_t eta_t^2
  - 加权平均形式（无需学习率单调）：
        sum_t eta_t E[L(theta_t)-L(theta*)] / sum_t eta_t
          <= ||theta_1-theta*||^2/(2 sum_t eta_t) + G^2 sum_t eta_t^2/(2 sum_t eta_t)
  - 验证：常数 eta=alpha/sqrt(T) 与 eta=alpha/sqrt(t) 的加权平均间隙，后者为 O(ln T/sqrt(T))。

参考：苏剑林《让炼丹更科学一些（二）：将结论推广到无界域》
      https://spaces.ac.cn/archives/11469

运行：python ch06_sgd_unbounded_convergence.py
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


def run(eta_fn, T, seed=0):
    """无投影 SGD；数据已中心化，故 theta*=0 且最优损失为 0。"""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=D)
    theta *= R0 / np.linalg.norm(theta)          # ||theta_1-theta*|| = R0

    data = np.stack([sample(rng) for _ in range(T)])
    data -= data.mean(axis=0)

    num = 0.0          # sum eta_t * gap_t
    eta_sum = 0.0
    eta2_sum = 0.0
    G2_obs = 0.0
    for t in range(1, T + 1):
        x = data[t - 1]
        g = theta - x
        eta = eta_fn(t, T)
        num += eta * 0.5 * np.sum(theta ** 2)   # 总体期望间隙 E[L(θ_t)-L(θ*)]
        eta_sum += eta
        eta2_sum += eta ** 2
        G2_obs = max(G2_obs, np.sum(g ** 2))
        theta = theta - eta * g
    return num / eta_sum, eta_sum, eta2_sum, G2_obs


def bound(eta_sum, eta2_sum, G2, R=R0):
    return R ** 2 / (2 * eta_sum) + G2 * eta2_sum / (2 * eta_sum)


def main():
    T_list = [200, 500, 1000, 2000, 5000, 10000, 20000]
    seeds = range(5)
    alpha = 0.2

    gap_decay, bnd_decay = [], []
    gap_const, bnd_const = [], []
    for T in T_list:
        gd, bd, gc, bc = [], [], [], []
        for s in seeds:
            g, es, e2, G2 = run(lambda t, T_: alpha / np.sqrt(t), T, seed=s)
            gd.append(g)
            bd.append(bound(es, e2, G2))
            eta = alpha / np.sqrt(T)
            g, es, e2, G2 = run(lambda t, T_, e=eta: e, T, seed=s)
            gc.append(g)
            bc.append(bound(es, e2, G2))
        gap_decay.append(np.mean(gd))
        bnd_decay.append(np.mean(bd))
        gap_const.append(np.mean(gc))
        bnd_const.append(np.mean(bc))

    # 加权恒等式式的数值核对：q_T 与加权平均的恒等关系
    rng = np.random.default_rng(0)
    w = rng.random(50) + 0.1
    q = rng.random(50)
    Tq = len(q)
    wT = np.cumsum(w[::-1])[::-1]
    rhs = np.sum(w * q) / wT[0]
    for k in range(Tq - 1):
        rhs += (1 / wT[k + 1] - 1 / wT[k]) * np.sum(w[k:] * (q[k:] - q[k]))
    print(f'加权恒等式误差：{abs(q[-1] - rhs):.2e}')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.loglog(T_list, gap_decay, 'o-', label=r'$\eta_t=\alpha/\sqrt{t}$')
    ax.loglog(T_list, gap_const, 's-', label=r'$\eta_t=\alpha/\sqrt{T}$')
    ref = gap_decay[0] * np.sqrt(np.log(T_list[0]) / np.log(np.array(T_list))) * \
        np.sqrt(np.array(T_list)[0] / T_list)
    ax.loglog(T_list, ref, 'k--', lw=1, label=r'参考斜率 $\sqrt{\ln T/T}$')
    ax.set_xlabel('训练步数 T')
    ax.set_ylabel('加权平均损失间隙')
    ax.set_title('无界域：加权平均间隙的收敛')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(T_list, gap_decay, 'o-', label=r'实测（$\eta_t=\alpha/\sqrt{t}$）')
    ax.loglog(T_list, bnd_decay, '^--', label='定理右端（加权形式）')
    ax.set_xlabel('训练步数 T')
    ax.set_ylabel('间隙 / 上界')
    ax.set_title('去掉有界性假设后上界依然成立')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_sgd_unbounded.png', dpi=150)

    print('T\t加权间隙(1/sqrt t)\t加权间隙(常数)\t上界(1/sqrt t)\t比值')
    for T, g1, g2, b in zip(T_list, gap_decay, gap_const, bnd_decay):
        print(f'{T}\t{g1:.6e}\t{g2:.6e}\t{b:.6e}\t{b / g1:.2f}')
    slope = (np.log(gap_decay[-1]) - np.log(gap_decay[0])) / \
            (np.log(T_list[-1]) - np.log(T_list[0]))
    print(f'加权间隙双对数斜率：{slope:.3f}（理论约 -0.5，含 ln T 修正）')
    print('已保存 fig_05_06_sgd_unbounded.png')


if __name__ == '__main__':
    main()
