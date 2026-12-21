# -*- coding: utf-8 -*-
"""
Lion/Tiger 优化器训练下的 Embedding 异常和对策
  - Tiger 更新：m_t = beta*m_{t-1} + (1-beta)*g_t，
                theta_t = theta_{t-1} - eta*[sign(m_t) + lambda*theta_{t-1}]
  - 低频 token 长期不出现时梯度为 0，动量指数衰减但 sign(m_t) 恒为 +-1，
    参数被恒速推向平衡点 theta* = -sign(m)/lambda，lambda=0.01 时恰为 +-100
  - 闭式解：theta_t = theta* + (1-eta*lambda)^t * (theta_0 - theta*)

参考：苏剑林《Lion/Tiger优化器训练下的Embedding异常和对策》
      https://spaces.ac.cn/archives/9736

运行：python ch06_lion_embedding.py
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

ETA, LAM, BETA = 1e-3, 1e-2, 0.9
M0 = 1.0                       # token 唯一一次出现时留下的动量分量


def tiger_frozen(T):
    """token 出现一次后长期消失：梯度恒为 0，sign(m) 冻结为常数。"""
    theta = np.zeros(T + 1)
    m = M0
    for t in range(1, T + 1):
        m *= BETA                  # 梯度为零，动量指数衰减
        theta[t] = theta[t - 1] - ETA * (np.sign(m) + LAM * theta[t - 1])
    return theta


def closed_form(t):
    """线性递推 theta_t = theta* + (1-eta*lam)^t (theta_0 - theta*)。"""
    star = -np.sign(M0) / LAM
    return star + (1 - ETA * LAM) ** t * (0.0 - star)


def population(T=60000, freqs=None, n_per=20, seed=0):
    """每种出现频率下并行模拟若干 token，返回最终 |theta| 的均值。"""
    rng = np.random.default_rng(seed)
    f = np.repeat(freqs, n_per)
    theta = np.zeros(f.size)
    m = np.zeros(f.size)
    for _ in range(T):
        appear = rng.random(f.size) < f
        gt = np.where(appear, 5.0 * theta + rng.normal(size=f.size), 0.0)
        m = BETA * m + (1 - BETA) * gt
        theta = theta - ETA * (np.sign(m) + LAM * theta)
    return np.abs(theta).reshape(freqs.size, n_per).mean(axis=1)


def main():
    T = 100000
    traj = tiger_frozen(T)
    t = np.arange(T + 1)
    ref = closed_form(t)
    err = np.max(np.abs(traj - ref))
    star = -1.0 / LAM
    print(f'权重衰减平衡点 1/lambda = {abs(star):.4f}')
    print(f'第 {T} 步 |theta| = {abs(traj[-1]):.4f}（解析 {abs(ref[-1]):.4f}）')
    print(f'模拟与闭式解最大偏差 {err:.3e}')
    t63 = np.log(1 - 0.632) / np.log(1 - ETA * LAM)
    print(f'到达 63.2% 平衡值所需步数 {t63:.1f}（1/(eta*lambda)={1/(ETA*LAM):.0f}）')

    # Adam 式“更新量正比于动量”的累计位移上限
    adam_drift = ETA / (1 - BETA)
    print(f'Adam 式线性衰减更新累计位移 <= {adam_drift:.4f}，与 100 相差 {abs(star)/adam_drift:.0f} 倍')

    # 不同出现频率下的群体结果
    freqs = np.array([2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 5e-2])
    gap = 1.0 / freqs
    sat = population(freqs=freqs)
    r = np.corrcoef(np.log(gap), sat)[0, 1]
    print('平均间隔 1/f 与 |theta| 的相关系数 %.4f' % r)
    print('f=2e-5 时平均 |theta| = %.2f；f=5e-2 时 = %.4f' % (sat[0], sat[-1]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.semilogx(t[1:], np.abs(traj[1:]), lw=1.2, label='Tiger（sign 冻结）')
    ax.semilogx(t[1:], ETA * (1 - BETA ** t[1:]) / (1 - BETA), '--',
                label='Adam 式（更新 ∝ 动量）')
    ax.axhline(abs(star), color='k', ls=':', lw=1, label=r'平衡点 $1/\lambda=100$')
    ax.set_xlabel('无梯度步数')
    ax.set_ylabel(r'$|\theta|$')
    ax.set_title('sign 冻结把参数推到 $\\pm 1/\\lambda$')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(gap, sat, 'o-')
    ax.set_xlabel('该 token 的平均出现间隔（步）')
    ax.set_ylabel(r'训练结束时平均 $|\theta|$')
    ax.set_title('频率越低，Embedding 越接近 ±100')
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_lion_embedding.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_lion_embedding.png')


if __name__ == '__main__':
    main()
