# -*- coding: utf-8 -*-
"""
基于 Amos 优化器思想推导出来的一些“炼丹策略”
  - 更新格式：theta_{t+1} = theta_t - (alpha_t*u_t + rho_t*theta_t)，eps_t = theta_t - theta*
  - 要求权重衰减不高阶失配：alpha_t^2*||u_t||^2 = 2*rho_t*(theta_t·eps_t)，并用 theta_t·eps_t ≈ q*||eps_t||^2
  - 由此 ||eps_t||^2 ≈ ||eps_0||^2 * exp(-2S_t)，S_t 满足差分方程 S_{t+1}-S_t = alpha_0*p*exp(-S_t)
  - 解得 exp(-2S_t) = 1/(alpha_0*p*t+1)^2，即学习率与衰减率都按 1/t^2 衰减

参考：苏剑林《基于Amos优化器思想推导出来的一些“炼丹策略”》
      https://spaces.ac.cn/archives/9344

运行：python ch06_amos_strategies.py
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

ALPHA0, Q, P = 1e-3, 1.0, 1.0


def schedule(t, alpha0=ALPHA0, p=P, q=Q, eps0=1.0):
    """式(21)：alpha_t 与 rho_t 的 1/t^2 衰减。"""
    decay = 1.0 / (alpha0 * p * t + 1.0) ** 2
    return alpha0 * eps0 * decay, alpha0 ** 2 / (2 * q) * decay


def s_recursion(T, alpha0=ALPHA0, p=P):
    """离散递推 S_{t+1} = S_t + alpha0*p*exp(-S_t)。"""
    S = np.zeros(T + 1)
    for t in range(T):
        S[t + 1] = S[t] + alpha0 * p * np.exp(-S[t])
    return S


def run_amos(T=200000, k=256, seed=0):
    """用式(21)的 schedule 实际优化一个以 0 为最优点的二次目标。"""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=k) * 0.1
    eps0 = np.linalg.norm(theta)
    hist = [eps0]
    for t in range(T):
        u = theta / np.linalg.norm(theta)          # 理想更新方向，cos(u, eps)=1
        a, r = schedule(t, eps0=eps0)
        theta = theta - a * u - r * theta
        hist.append(np.linalg.norm(theta))
    return eps0, np.array(hist)


def main():
    T = 200000
    S = s_recursion(T)
    closed = 1.0 / (ALPHA0 * P * np.arange(T + 1) + 1.0) ** 2
    print(f'ODE 闭式解 1/(alpha0*p*t+1)^2 与离散递推的最大相对误差 '
          f'{np.max(np.abs(np.exp(-2*S) - closed) / closed):.3e}')
    print(f'exp(-2S) 在第 {T} 步为 {np.exp(-2*S[-1]):.3e}，闭式 {closed[-1]:.3e}')

    t_half = (np.sqrt(2) - 1) / (ALPHA0 * P)
    print(f'学习率降为一半的步数 T = (sqrt(2)-1)/(alpha0*p) = {t_half:.1f}')
    print(f'实际 exp(-2S) 在 t=T 处 = {np.exp(-2*S[int(t_half)]):.4f}（目标 0.5）')

    # 学习率与衰减率的比值：lambda = rho/alpha 不随步数变化
    lamps = []
    for t in [0, 1000, 10000, 100000]:
        a, r = schedule(t, eps0=1.0)
        lamps.append(r / a)
    print(f'\nrho_t/alpha_t 在 t=0,1e3,1e4,1e5 处：'
          f'{lamps[0]:.6f}, {lamps[1]:.6f}, {lamps[2]:.6f}, {lamps[3]:.6f}')

    # BERT base 的数值：sign 类更新 ||u||=sqrt(k)，kernel 的 ||eps0||=sqrt(k)*sigma
    d = 768
    sigma = 1.0 / np.sqrt(d)
    eps0 = np.sqrt(d) * sigma
    a0 = ALPHA0 * eps0 / np.sqrt(d)
    lam = ALPHA0 * np.sqrt(d) / (2 * Q * eps0)
    print(f'\nd=768：eta0 = {a0:.3e}，lambda = {lam:.4f}')

    eps0_sim, hist = run_amos(T=100000)
    t = np.arange(hist.size)
    pred = eps0_sim / (ALPHA0 * P * t + 1.0)
    rel = np.abs(hist - pred) / pred
    print(f'\n端到端验证：||eps_t||/预测 的相对误差 '
          f't=0/1e3/1e4/1e5 处 {rel[0]:.2e}/{rel[1000]:.2e}/{rel[10000]:.2e}/{rel[-1]:.2e}')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ts = np.logspace(2, 5, 200)
    a_s = np.array([schedule(t, eps0=1.0)[0] for t in ts])
    r_s = np.array([schedule(t, eps0=1.0)[1] for t in ts])
    ax = axes[0]
    ax.loglog(ts, a_s / a_s[0], label=r'$\alpha_t/\alpha_0$')
    ax.loglog(ts, r_s / r_s[0], label=r'$\rho_t/\rho_0$')
    ax.loglog(ts, (ts / ts[0]) ** -2, 'k--', lw=1, label=r'参考斜率 $t^{-2}$')
    ax.set_xlabel('步数 t')
    ax.set_ylabel('相对取值')
    ax.set_title('学习率与衰减率同步按 $1/t^2$ 衰减')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(t[1:], hist[1:], label='数值轨迹')
    ax.loglog(t[1:], pred[1:], 'k--', lw=1, label=r'$\|\varepsilon_0\|/(\alpha_0 p t+1)$')
    ax.set_xlabel('步数 t')
    ax.set_ylabel(r'$\|\varepsilon_t\|$')
    ax.set_title('误差按 $1/t$ 的双曲律收敛')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_amos_strategies.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_amos_strategies.png')


if __name__ == '__main__':
    main()
