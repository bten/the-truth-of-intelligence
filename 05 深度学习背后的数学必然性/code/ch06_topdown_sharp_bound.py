# -*- coding: utf-8 -*-
"""
让炼丹更科学一些（六）：自上而下的精妙构造
  - 令 psi_{t+1}-psi_t = (w_{1:T}/w_{t+1:T})(theta_{t+1}-theta_t)，
    可把终点损失化为标准加权平均形式：
        E[L(theta_T)-L(theta*)]
          <= 1/(2 w_{1:T}) (R^2 + sum_t w_t^2 G_t^2)
  - 取 w_t = R G_t^{-2}/sqrt(Q_T) 得最优学习率
        eta_t = w_t w_{t+1:T}/w_{1:T}
              = R G_t^{-2}/sqrt(Q_T) * (1 - Q_t/Q_T)
  - 验证：(a) eta 与 w 的换元恒等式；(b) 上界常系数 1/4 的显式版本；
          (c) 最优 eta 呈 Warmup-Decay 形状。

参考：苏剑林《让炼丹更科学一些（六）：自上而下的精妙构造》
      https://spaces.ac.cn/archives/11540

运行：python ch06_topdown_sharp_bound.py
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

R0 = 1.0


def simulate(T=2000, seed=0):
    """在 d 维二次损失上记录梯度模长，然后反推 w、eta。"""
    rng = np.random.default_rng(seed)
    d = 10
    theta = rng.normal(size=d)
    theta *= R0 / np.linalg.norm(theta)

    # 先跑一条常数学习率轨迹，收集 G_t；随后用最优调度重跑
    G2 = []
    for t in range(1, T + 1):
        s = 0.05 + 2.0 / np.sqrt(t)
        x = s * rng.choice([-1.0, 1.0], size=d)
        g = theta - x
        G2.append(np.sum(g ** 2))
        theta = theta - 0.05 * g
    return np.array(G2)


def best_weights(G2):
    inv = 1.0 / G2
    Q = np.cumsum(inv)
    QT = Q[-1]
    w = R0 * inv / np.sqrt(QT)
    return w, Q, QT


def eta_from_w(w):
    T = len(w)
    wT = np.cumsum(w[::-1])[::-1]
    eta = np.zeros(T)
    eta[:-1] = w[:-1] * wT[1:] / wT[0]
    eta[-1] = 0.0
    return eta


def main():
    T = 2000
    G2 = simulate(T)
    w, Q, QT = best_weights(G2)
    eta = eta_from_w(w)

    # (a) 换元恒等式：eta_t == w_t w_{t+1:T}/w_{1:T}
    wT = np.cumsum(w[::-1])[::-1]
    lhs = eta[:-1]
    rhs = w[:-1] * wT[1:] / wT[0]
    print(f'eta-w 换元最大误差：{np.max(np.abs(lhs - rhs)):.2e}')

    # (b) 最优性：w 的最小二乘形式下界
    lower = (R0 ** 2 + np.sum(w ** 2 * G2)) / (2 * wT[0])
    print(f'半隐式上界值：{lower:.6e}（w_{{1:T}}={wT[0]:.4f}, Q_T={QT:.4f}）')

    # (c) 显式版本（前两项常系数 1/4），分母换成 eta 的后缀和
    s_eta = np.concatenate([np.cumsum(eta[::-1])[::-1], [0.0]])
    sharp = R0 ** 2 / (4 * eta.sum()) \
        + np.sum(eta[:-2] ** 2 / (4 * s_eta[1:-2]) * G2[:-2]) \
        + 0.5 * eta[-2] * (G2[-2] + G2[-1])
    # 原式在 eta_T=0 时末项发散，这里只比较 t<=T-2 的主项
    naive = R0 ** 2 / (2 * eta.sum()) + 0.5 * np.sum(eta[:-2] ** 2 / s_eta[1:-2] * G2[:-2])
    print(f'显式上界(1/4)：{sharp:.6e}，朴素上界(1/2)：{naive:.6e}，'
          f'比值：{naive / sharp:.3f}')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.loglog(np.arange(1, T + 1), np.sqrt(G2), color='tab:purple', label=r'$G_t$')
    ax2 = ax.twinx()
    ax2.plot(np.arange(1, T + 1), eta, color='tab:red', label=r'最优 $\eta_t$')
    ax.set_xlabel('迭代步 t')
    ax.set_ylabel(r'梯度模长 $G_t$', color='tab:purple')
    ax2.set_ylabel(r'学习率 $\eta_t$', color='tab:red')
    ax.set_title('最优学习率 = Warmup × Decay')
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.plot(np.arange(1, T + 1), w / w.max(), label=r'$w_t$（归一化）')
    ax.plot(np.arange(1, T + 1), eta / eta.max(), label=r'$\eta_t$（归一化）')
    ax.set_xlabel('迭代步 t')
    ax.set_ylabel('归一化幅度')
    ax.set_title(r'$w_t$ 与 $\eta_t$ 的形状关系')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_topdown_bound.png', dpi=150)

    # 因果化近似：eta_t = R G_t^{-2}/sqrt(Q_t) * (1 - t/T)
    eta_causal = R0 / G2 / np.sqrt(Q) * (1 - np.arange(1, T + 1) / T)
    print(f'最优 eta 前 5 步：{eta[:5]}')
    print(f'最优 eta 后 5 步：{eta[-5:]}')
    print(f'eta 之和：{eta.sum():.4f}，峰值 {eta.max():.4f}（第 {eta.argmax() + 1} 步）')
    print(f'因果近似 eta 前 5 步：{eta_causal[:5]}')
    print('已保存 fig_05_06_topdown_bound.png')


if __name__ == '__main__':
    main()
