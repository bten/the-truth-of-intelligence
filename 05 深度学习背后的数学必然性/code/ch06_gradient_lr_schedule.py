# -*- coding: utf-8 -*-
"""
让炼丹更科学一些（五）：基于梯度精调学习率
  - 由凸性 + 恒等式求和得
        sum_t eta_t E[L(theta_t)-L(phi)] <= ||theta_1-phi||^2/2 + 1/2 sum_t eta_t^2 G_t^2
  - 三层结论对应的最优学习率（均违反因果律，需改写）：
      * 平均损失：eta_t = R/sqrt(sum_{k<=t} G_k^2)              （AdaGrad 雏形）
      * 梯度反比：eta_t = R G_t^{-2}/sqrt(sum_{k<=t} G_k^{-2})  （解释 Warmup）
      * 终点损失：eta_t = R/sqrt(T * V_t)，V 侧重近期梯度     （接近 RMSProp/Adam）
  - 实验：构造梯度模长先大后小的在线回归，比较三种调度。

参考：苏剑林《让炼丹更科学一些（五）：基于梯度精调学习率》
      https://spaces.ac.cn/archives/11530

运行：python ch06_gradient_lr_schedule.py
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

D = 10
T = 4000
R0 = 1.0


def grad_scale(t):
    """模拟训练早期梯度大、后期趋于平稳的常见形态。"""
    return 0.05 + 2.0 / np.sqrt(t)


def run(kind):
    rng = np.random.default_rng(0)
    theta = rng.normal(size=D)
    theta *= R0 / np.linalg.norm(theta)

    Q = 0.0        # sum G^{-2}
    V = 0.0        # sum G^2
    losses = []
    etas = []
    G2s = []
    for t in range(1, T + 1):
        s = grad_scale(t)
        # 零均值 ±s 的随机样本，保证总体最优为 0
        x = s * rng.choice([-1.0, 1.0], size=D)
        g = theta - x
        G2 = max(np.sum(g ** 2), 1e-12)
        G2s.append(G2)
        Q += 1.0 / G2
        V += G2

        if kind == 'constant':
            eta = 0.05
        elif kind == 'adagrad':
            eta = R0 / np.sqrt(V)
        elif kind == 'grad_inv':
            eta = R0 / G2 / np.sqrt(Q)
        elif kind == 'last_iterate':
            # 终点版：分母加权更关注近期梯度
            Vw = sum(G2s[k] / max(1, t - k) for k in range(t))
            eta = R0 / np.sqrt(t * max(Vw, 1e-12))
        else:
            raise ValueError(kind)
        eta = min(eta, 1.0)
        etas.append(eta)
        losses.append(0.5 * np.sum(theta ** 2))
        theta = theta - eta * g
    losses.append(0.5 * np.sum(theta ** 2))
    return np.array(losses), np.array(etas), np.array(G2s)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    names = {
        'constant': '常数学习率',
        'adagrad': r'AdaGrad 型 $R/\sqrt{\sum G^2}$',
        'grad_inv': r'梯度反比 $RG_t^{-2}/\sqrt{Q_t}$',
        'last_iterate': r'终点型 $R/\sqrt{tV_t}$',
    }
    colors = {'constant': 'gray', 'adagrad': 'tab:blue',
              'grad_inv': 'tab:red', 'last_iterate': 'tab:green'}
    results = {}
    for kind in names:
        losses, etas, G2s = run(kind)
        results[kind] = losses
        axes[0].semilogy(losses, label=names[kind], color=colors[kind], lw=1.2)
        axes[1].semilogy(etas, label=names[kind], color=colors[kind], lw=1.2)

    axes[0].set_xlabel('迭代步 t')
    axes[0].set_ylabel(r'$\frac{1}{2}\|\theta_t\|^2$')
    axes[0].set_title('不同梯度型学习率的收敛曲线')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, which='both')

    axes[1].set_xlabel('迭代步 t')
    axes[1].set_ylabel(r'学习率 $\eta_t$')
    axes[1].set_title('学习率轨迹：Warmup 与 Decay')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, which='both')

    _, _, G2 = run('constant')
    axes[2].loglog(np.arange(1, T + 1), np.sqrt(G2),
                   color='tab:purple', lw=1.0, label=r'梯度模长 $G_t$')
    axes[2].set_xlabel('迭代步 t')
    axes[2].set_ylabel(r'$G_t$')
    axes[2].set_title('构造的先大后小梯度模长')
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_gradient_lr.png', dpi=150)

    print('策略\t终点损失\t最小损失')
    for kind, losses in results.items():
        print(f'{kind}\t{losses[-1]:.6e}\t{losses.min():.6e}')
    print('各策略在第 50/200/1000 步的损失：')
    for kind, losses in results.items():
        print(f'{kind}\t{losses[50]:.3e}\t{losses[200]:.3e}\t{losses[1000]:.3e}')

    # 因果律修正的代价：sum eta_t G_t^2 <= 3 R sqrt(V_T)
    losses, etas, G2s = run('adagrad')
    lhs = np.sum(etas * G2s)
    rhs = 3 * R0 * np.sqrt(np.sum(G2s))
    print(f'AdaGrad 因果化界：LHS={lhs:.4f}, 3R.sqrt(V_T)={rhs:.4f}, 比值={lhs / rhs:.3f}')
    print('已保存 fig_05_06_gradient_lr.png')


if __name__ == '__main__':
    main()
