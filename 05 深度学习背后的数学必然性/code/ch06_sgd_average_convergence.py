# -*- coding: utf-8 -*-
"""
让炼丹更科学一些（一）：SGD 的平均损失收敛
  - 投影 SGD：theta_{t+1} = Pi_Theta(theta_t - eta_t g_t)；
  - 结论：平均损失间隙 <= R^2/(2 T eta_T) + G^2/(2T) sum_t eta_t；
  - 验证常数学习率 R/(G sqrt(T)) 与衰减学习率 1/sqrt(t) 的 O(1/sqrt(T)) 速率。

参考：苏剑林《让炼丹更科学一些（一）：SGD的平均损失收敛》
      https://spaces.ac.cn/archives/9902

运行：python ch06_sgd_average_convergence.py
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
R_THETA = 1.0          # 有界凸集 Theta 的半径（球）
DATA_R = 0.8           # 采样数据的半径


def sample(rng):
    """在半径 DATA_R 的球内均匀采样一个训练子集（这里退化为单个样本）。"""
    v = rng.normal(size=D)
    v /= np.linalg.norm(v)
    r = DATA_R * rng.random() ** (1.0 / D)
    return r * v


def loss(x, theta):
    return 0.5 * np.sum((theta - x) ** 2)


def project(theta):
    n = np.linalg.norm(theta)
    return theta if n <= R_THETA else theta * (R_THETA / n)


def run(eta_fn, T, seed=0, theta_star=None):
    """跑 T 步投影 SGD，返回平均损失间隙、观察到的 R、G 与轨迹终点。"""
    rng = np.random.default_rng(seed)
    theta = np.zeros(D)
    if theta_star is None:
        theta_star = np.zeros(D)

    # 预先采好 T 个样本并中心化，使经验均值严格为 0（即 theta* = 0 是总体最优）
    data = np.stack([sample(rng) for _ in range(T)])
    data -= data.mean(axis=0)

    gap_sum = 0.0
    G_obs = 0.0
    R_obs = 0.0
    eta_sum = 0.0
    for t in range(1, T + 1):
        x = data[t - 1]
        g = theta - x                     # 真梯度：∇_θ 0.5||θ-x||² = θ-x
        eta = eta_fn(t, T)
        # 先用更新前的 theta 记录损失，再执行一步投影 SGD
        gap_sum += loss(x, theta) - loss(x, theta_star)
        theta = project(theta - eta * g)
        G_obs = max(G_obs, np.linalg.norm(g))
        R_obs = max(R_obs, np.linalg.norm(theta - theta_star))
        eta_sum += eta
    return gap_sum / T, R_obs, G_obs, eta_sum, theta


def bound(T, eta_T, eta_sum, R=2 * R_THETA, G=None):
    return R ** 2 / (2 * T * eta_T) + (G ** 2) / (2 * T) * eta_sum


def main():
    T_list = [200, 500, 1000, 2000, 5000, 10000, 20000]
    seeds = [0, 1, 2]

    # ---------- 衰减学习率 eta_t = alpha / sqrt(t) ----------
    alpha = 0.2
    gap_decay = []
    bounds_decay = []
    for T in T_list:
        vals, bnds = [], []
        for s in seeds:
            gap, R_obs, G_obs, eta_sum, _ = run(
                lambda t, T_, a=alpha: a / np.sqrt(t), T, seed=s)
            vals.append(gap)
            bnds.append(bound(T, alpha / np.sqrt(T), eta_sum, R=2 * R_THETA, G=G_obs))
        gap_decay.append(np.mean(vals))
        bounds_decay.append(np.mean(bnds))

    # ---------- 常数学习率 eta = R / (G sqrt(T)) ----------
    G_ref = 0.8 + R_THETA          # 保守估计：||x - theta|| <= DATA_R + R_THETA
    gap_const = []
    for T in T_list:
        eta = R_THETA / (G_ref * np.sqrt(T))
        vals = [run(lambda t, T_, e=eta: e, T, seed=s)[0] for s in seeds]
        gap_const.append(np.mean(vals))

    # ---------- 绘制 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.loglog(T_list, gap_decay, 'o-', label=r'$\eta_t=\alpha/\sqrt{t}$')
    ax.loglog(T_list, gap_const, 's-', label=r'$\eta_t=R/(G\sqrt{T})$')
    ref = gap_decay[0] * np.sqrt(T_list[0]) / np.sqrt(np.array(T_list))
    ax.loglog(T_list, ref, 'k--', lw=1, label=r'参考斜率 $T^{-1/2}$')
    ax.set_xlabel('训练步数 T')
    ax.set_ylabel('平均损失间隙')
    ax.set_title('两种学习率策略都按 O(1/√T) 收敛')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(T_list, gap_decay, 'o-', label='实测平均间隙')
    ax.loglog(T_list, bounds_decay, '^--', label='定理右端上界')
    ax.set_xlabel('训练步数 T')
    ax.set_ylabel('间隙 / 上界')
    ax.set_title('理论上界始终压住实测间隙')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_sgd_avg_convergence.png', dpi=150)

    # ---------- 数值输出 ----------
    print('T\teta=a/sqrt(t)\tconstant eta\tbound(decay)')
    for T, g1, g2, b in zip(T_list, gap_decay, gap_const, bounds_decay):
        print(f'{T}\t{g1:.6e}\t{g2:.6e}\t{b:.6e}')
    slope = (np.log(gap_decay[-1]) - np.log(gap_decay[0])) / \
            (np.log(T_list[-1]) - np.log(T_list[0]))
    print(f'实测双对数斜率（衰减学习率）：{slope:.3f}（理论 -0.5）')
    print('已保存 fig_05_06_sgd_avg_convergence.png')


if __name__ == '__main__':
    main()
