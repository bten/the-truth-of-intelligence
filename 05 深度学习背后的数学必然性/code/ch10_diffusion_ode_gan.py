# -*- coding: utf-8 -*-
"""
作为扩散 ODE 的 GAN：判别器估的是 log(p/q)，生成器把"样本的一步"翻译成"参数的一步"
  - Wasserstein 梯度流 ∂q/∂t = -div(q grad log r)，r=p/q，对应 ODE dx/dt = grad log r
  - Vanilla GAN 的判别器最优解 D*(x)=log p(x)/q(x)，恰好就是 log r
  - 每轮：用判别器走一步 x <- x + eps*grad D，再让 g_theta 去追这一步
  - 验证：logistic 回归能复原 D* 的二次型系数；W2 随轮数收敛到 0；
          同一判别器下"一步"稳定、"十步"过冲

参考：苏剑林《生成扩散模型漫谈（十九）：作为扩散ODE的GAN》
      https://spaces.ac.cn/archives/9662

运行：python ch10_diffusion_ode_gan.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

MP = np.array([1.0, 0.5])
SP2 = 0.6                       # 目标分布 p = N(MP, SP2 I)
EPS = 0.3


def logp(x):
    return -0.5 * ((x - MP) ** 2).sum(1) / SP2


def logq(x, m, s2):
    return -0.5 * ((x - m) ** 2 / s2).sum(1) - 0.5 * np.log(s2).sum()


def gradD(x, m, s2):
    """grad_x [log p - log q] = -grad log q + grad log p。"""
    return -(x - MP) / SP2 + (x - m) / s2


def w2_gauss(m1, s1, m2, s2):
    return np.sqrt(((m1 - m2) ** 2).sum() + ((s1 - s2) ** 2).sum())


def main():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(8192, 2))

    # ---------- 1. logistic 回归复原 D* = log(p/q) ----------
    n = 8192
    xp = MP + np.sqrt(SP2) * rng.normal(size=(n, 2))
    xq = rng.normal(size=(n, 2))
    X = np.vstack([xp, xq])
    y = np.concatenate([np.ones(n), np.zeros(n)])
    phi = np.column_stack([np.ones(2 * n), X[:, 0], X[:, 1], X[:, 0] ** 2, X[:, 1] ** 2])
    # 理论系数（含常数项，logistic 只定到常数，故只比前 5 个）
    w_true = np.array([0.0, MP[0] / SP2, MP[1] / SP2, -0.5 / SP2 + 0.5, -0.5 / SP2 + 0.5])
    w = np.zeros(5)
    for _ in range(4000):
        p = 1 / (1 + np.exp(-phi @ w))
        w -= 0.5 * phi.T @ (p - y) / len(y)
    err = np.abs(w[1:] - w_true[1:]).max() / np.abs(w_true[1:]).max()
    print('logistic 判别器复原 log(p/q) 的二次型系数：最大相对误差 %.3e' % err)
    print('  拟合 [x1,x2,x1^2,x2^2] = %s' % np.round(w[1:], 4))
    print('  理论 [x1,x2,x1^2,x2^2] = %s' % np.round(w_true[1:], 4))

    # ---------- 2. 交替训练：一步 vs 十步，以及判别器有偏时的放大 ----------
    def run(inner, bias=0.0, rounds=40):
        """每轮重新估一次速度场（等价于重新训一次判别器），然后走 inner 步。"""
        m = np.zeros(2); s2 = np.ones(2)
        hist = [(w2_gauss(m, np.sqrt(s2), MP, np.sqrt(SP2)), m.copy(), s2.copy())]
        for _ in range(rounds):
            for _ in range(inner):
                x = m + np.sqrt(s2) * z
                gx = gradD(x, m, s2) + bias * (x - MP) / SP2   # bias 模拟判别器的估计偏差
                m = m + EPS * gx.mean(0)             # 平动：参数追样本
                s2 = s2 + 2 * np.sqrt(s2) * EPS * (gx * z).mean(0)   # 尺度：s^2 的链式法则
            hist.append((w2_gauss(m, np.sqrt(s2), MP, np.sqrt(SP2)), m.copy(), s2.copy()))
        return hist

    one = run(1)
    ten = run(10)
    one_b = run(1, bias=0.2)
    ten_b = run(10, bias=0.2)
    for k in [0, 5, 10, 20, 40]:
        print('第 %2d 轮：无偏 一步=%.6f 十步=%.6f | 有偏(bias=0.2) 一步=%.6f'
              % (k, one[k][0], ten[k][0], one_b[k][0]))
    print('一步规则终点：m=%s  s=%s' % (np.round(one[-1][1], 4),
                                     np.round(np.sqrt(one[-1][2]), 4)))
    print('有偏规则终点：m=%s  s=%s（偏置把有效方差改成 0.6/0.8，理论 s=%.4f）'
          % (np.round(one_b[-1][1], 4), np.round(np.sqrt(one_b[-1][2]), 4),
             np.sqrt(0.75)))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot([h[0] for h in one], 'b-o', ms=3, label='无偏判别器，每轮一步')
    ax.plot([h[0] for h in one_b], 'r-s', ms=3, label='有偏判别器，每轮一步')
    ax.plot([h[0] for h in ten_b], 'g-^', ms=3, label='有偏判别器，每轮十步')
    ax.set_yscale('log')
    ax.set_xlabel('交替轮数'); ax.set_ylabel('W2(q_k, p)')
    ax.set_title('无偏时收敛到 0；有偏时被"多走几步"放大')
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.plot([h[1][0] for h in one], 'b-', label='均值 m1')
    ax.plot([h[1][1] for h in one], 'b--', label='均值 m2')
    ax.axhline(MP[0], color='k', lw=0.8, ls=':'); ax.axhline(MP[1], color='k', lw=0.8, ls=':')
    ax.plot([np.sqrt(h[2][0]) for h in one], 'g-', label='标准差 s1')
    ax.plot([np.sqrt(h[2][1]) for h in one], 'g--', label='标准差 s2')
    ax.axhline(np.sqrt(SP2), color='r', lw=0.8, ls=':')
    ax.set_xlabel('交替轮数'); ax.set_ylabel('参数')
    ax.set_title('样本运动被翻译成参数运动，收敛到 p 的矩')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_10_diffusion_ode_gan.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
