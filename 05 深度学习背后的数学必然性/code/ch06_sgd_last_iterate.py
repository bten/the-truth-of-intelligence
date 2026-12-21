# -*- coding: utf-8 -*-
"""
让炼丹更科学一些（三）：SGD 的终点损失收敛
  - 关键恒等式：q_T = (1/T) sum_t q_t
                 + sum_{k=1}^{T-1} 1/[k(k+1)] sum_{t=T-k}^{T} (q_t - q_{T-k})
  - 终点界：E[L(theta_T)-L(theta*)]
        <= ||theta_1-theta*||^2/(2 T eta_T) + G^2/2 * sum_t eta_t^2/eta_T
           + G^2/2 * sum_{t=1}^{T-1} (eta_t^2/eta_T)/(T-t)
  - 验证：常数学习率终点间隙 ~ sqrt(ln T/T)，eta=alpha/sqrt(t) 时 ~ ln T/sqrt(T)；
          同时对比平均损失与终点损失两条曲线。

参考：苏剑林《让炼丹更科学一些（三）：SGD的终点损失收敛》
      https://spaces.ac.cn/archives/11480

运行：python ch06_sgd_last_iterate.py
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
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=D)
    theta *= R0 / np.linalg.norm(theta)
    data = np.stack([sample(rng) for _ in range(T)])
    data -= data.mean(axis=0)

    gaps = []
    eta_list = []
    G2 = 0.0
    for t in range(1, T + 1):
        x = data[t - 1]
        g = theta - x
        gaps.append(0.5 * np.sum(theta ** 2))   # 总体期望损失间隙（θ*=0）
        eta = eta_fn(t, T)
        eta_list.append(eta)
        G2 = max(G2, np.sum(g ** 2))
        theta = theta - eta * g
    return np.array(gaps), np.array(eta_list), G2


def last_bound(etas, G2, R=R0):
    T = len(etas)
    eta_T = etas[-1]
    tail = np.sum(etas[:-1] ** 2 / eta_T / (T - np.arange(1, T))) + eta_T
    return R ** 2 / (2 * T * eta_T) + G2 * np.sum(etas ** 2) / (2 * T * eta_T) + \
        G2 / 2 * tail


def main():
    T_list = [200, 500, 1000, 2000, 5000, 10000, 20000]
    seeds = range(10)
    alpha = 0.2

    last_decay, avg_decay, bnd_decay = [], [], []
    last_const = []
    for T in T_list:
        ld, ad, bd, lc = [], [], [], []
        for s in seeds:
            gaps, etas, G2 = run(lambda t, T_: alpha / np.sqrt(t), T, seed=s)
            ld.append(gaps[-1])
            ad.append(gaps.mean())
            bd.append(last_bound(etas, G2))
            eta = alpha / np.sqrt(T)
            gaps2, _, _ = run(lambda t, T_, e=eta: e, T, seed=s)
            lc.append(gaps2[-1])
        last_decay.append(np.mean(ld))
        avg_decay.append(np.mean(ad))
        bnd_decay.append(np.mean(bd))
        last_const.append(np.mean(lc))

    # 恒等式数值核对
    rng = np.random.default_rng(0)
    q = rng.random(120)
    T = len(q)
    rhs = q.mean()
    for k in range(1, T):
        rhs += np.sum(q[T - k - 1:] - q[T - k - 1]) / (k * (k + 1))
    print(f'终点恒等式误差：{abs(q[-1] - rhs):.2e}')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.loglog(T_list, avg_decay, 's-', label='平均损失间隙')
    ax.loglog(T_list, last_decay, 'o-', label=r'终点损失间隙（$\eta_t=\alpha/\sqrt{t}$）')
    ax.loglog(T_list, last_const, '^-', label=r'终点损失间隙（常数 $\eta$）')
    ref = last_decay[0] * np.sqrt(np.log(T_list[0]) / np.log(np.array(T_list))) * \
        np.sqrt(np.array(T_list)[0] / T_list)
    ax.loglog(T_list, ref, 'k--', lw=1, label=r'参考斜率 $\sqrt{\ln T/T}$')
    ax.set_xlabel('训练步数 T')
    ax.set_ylabel('损失间隙')
    ax.set_title('终点损失与平均损失的收敛对比')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(T_list, last_decay, 'o-', label='实测终点间隙')
    ax.loglog(T_list, bnd_decay, '^--', label='定理终点上界')
    ax.set_xlabel('训练步数 T')
    ax.set_ylabel('间隙 / 上界')
    ax.set_title('终点上界始终高于实测值')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_sgd_last_iterate.png', dpi=150)

    print('T\t终点间隙\t平均间隙\t终点(常数eta)\t终点上界\t上界/实测')
    for T, l, a, c, b in zip(T_list, last_decay, avg_decay, last_const, bnd_decay):
        print(f'{T}\t{l:.6e}\t{a:.6e}\t{c:.6e}\t{b:.6e}\t{b / l:.2f}')
    print('已保存 fig_05_06_sgd_last_iterate.png')


if __name__ == '__main__':
    main()
