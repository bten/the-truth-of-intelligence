# -*- coding: utf-8 -*-
"""
得分匹配 = 条件得分匹配：两者只差一个与参数无关的常数
  - DSM:  E_{x_t} || grad log p_t(x_t) - s_theta(x_t) ||^2
  - CSM:  E_{x0,x_t} || grad log p_t(x_t|x0) - s_theta(x_t) ||^2
  - 恒等式：grad log p_t(x_t) = E[grad log p_t(x_t|x0) | x_t]（Tweedie / 贝叶斯），
            于是 CSM = DSM + C，C = E||grad log p_t(x_t|x0)||^2 - E||grad log p_t(x_t)||^2
  - 有限样本下用 B 个 x0 自归一化估出 grad log p_t，再代入平方损失，偏差恰为 C/B 量级

参考：苏剑林《生成扩散模型漫谈（十八）：得分匹配 = 条件得分匹配》
      https://spaces.ac.cn/archives/9509

运行：python ch10_score_matching_conditional.py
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

W = np.array([0.3, 0.7])
M0 = np.array([-1.5, 1.0])
V0 = np.array([0.25, 0.16])
ALPHA, SIG = 0.8, 0.6
BETA = SIG ** 2


def q(x0):
    """对数密度的混合权重（未归一化）。"""
    d = np.exp(-0.5 * (x0[:, None] - M0[None, :]) ** 2 / V0[None, :])
    return W[None, :] * d / np.sqrt(2 * np.pi * V0)[None, :]


def score_pt(x):
    """p_t 的得分，p_t 仍是同权重的高斯混合。"""
    m = ALPHA * M0
    v = ALPHA ** 2 * V0 + BETA
    d = np.exp(-0.5 * (x[:, None] - m[None, :]) ** 2 / v[None, :])
    num = (W[None, :] * d / np.sqrt(2 * np.pi * v)[None, :] * (-(x[:, None] - m[None, :]) / v[None, :])).sum(1)
    den = (W[None, :] * d / np.sqrt(2 * np.pi * v)[None, :]).sum(1)
    return num / den


def sample_p0(rng, n):
    k = rng.choice(2, size=n, p=W)
    return M0[k] + np.sqrt(V0[k]) * rng.normal(size=n)


def main():
    rng = np.random.default_rng(0)
    N = 2000000
    x0 = sample_p0(rng, N)
    xt = ALPHA * x0 + SIG * rng.normal(size=N)
    sc = score_pt(xt)                       # E[target | xt]
    tg = -(xt - ALPHA * x0) / BETA          # 条件得分

    print('两个目标的差 C = E||target||^2 - E||score||^2 = %.6f' % (np.mean(tg ** 2) - np.mean(sc ** 2)))
    print('逐样本核对 E[(target-score)^2] = %.6f（应与 C 相同）' % np.mean((tg - sc) ** 2))

    # ---------- 1. 对参数 theta=(a,b)，s(x)=a+b x：两个目标只差常数 ----------
    diffs = []
    for a in [-1.0, 0.0, 1.0]:
        for b in [-0.5, 0.0, 0.5]:
            s = a + b * xt
            J_dsm = np.mean((sc - s) ** 2)
            J_csm = np.mean((tg - s) ** 2)
            diffs.append(J_csm - J_dsm)
    C = np.mean(tg ** 2) - np.mean(sc ** 2)
    print('9 组 (a,b) 上 J_CSM-J_DSM 的极差：%.3e（常数为 %.6f）'
          % (max(diffs) - min(diffs), C))

    # ---------- 2. 最优参数相同 ----------
    X = np.column_stack([np.ones(N), xt])
    th_dsm = np.linalg.lstsq(X, sc, rcond=None)[0]
    th_csm = np.linalg.lstsq(X, tg, rcond=None)[0]
    print('线性拟合 theta*_DSM=%s，theta*_CSM=%s，差 %.2e'
          % (np.round(th_dsm, 6), np.round(th_csm, 6), np.abs(th_dsm - th_csm).max()))

    # ---------- 3. 有限样本：直接估得分再做平方损失，B 小时严重高估 ----------
    M = 2000
    xs = xt[:M]
    true_sq = np.mean(sc ** 2)              # theta=0 时的真值 E||score||^2
    est_B, est_val = [], []
    for B in [1, 2, 4, 8, 16, 32, 64, 256]:
        vals = []
        for _ in range(20):
            idx = rng.integers(0, N, size=(M, B))
            x0b = x0[idx]                                    # 每个测试点配 B 个 x0
            u = -0.5 * (xs[:, None] - ALPHA * x0b) ** 2 / BETA
            w = np.exp(u - u.max(1, keepdims=True))
            shat = (w * (-(xs[:, None] - ALPHA * x0b) / BETA)).sum(1) / w.sum(1)
            vals.append(np.mean(shat ** 2))
        est_B.append(B); est_val.append(np.mean(vals))
        print('B=%3d：代入损失的估计 %.4f（真值 %.4f，相对误差 %+.1f%%）'
              % (B, est_val[-1], true_sq, 100 * (est_val[-1] / true_sq - 1)))
    M2 = 20000
    se = np.std(tg[:M2] ** 2) / np.sqrt(M2)
    print('条件得分匹配的单个样本估计 J_CSM=%.4f±%.4f（真值 %.4f）'
          % (np.mean(tg[:M2] ** 2), se, np.mean(tg ** 2)))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    grid = np.linspace(-3.5, 3.5, 400)
    dens = np.zeros_like(grid)
    for wj, mj, vj in zip(W, ALPHA * M0, ALPHA ** 2 * V0 + BETA):
        dens += wj * np.exp(-0.5 * (grid - mj) ** 2 / vj) / np.sqrt(2 * np.pi * vj)
    axes[0].plot(grid, dens, 'b-', label='p_t(x)')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('密度')
    ax2 = axes[0].twinx()
    ax2.plot(grid, score_pt(grid), 'r-', label='score 与条件得分的均值')
    ax2.set_ylabel('得分', color='r')
    axes[0].set_title('条件得分的条件期望恰是总体得分')
    axes[0].legend(fontsize=8, loc='upper left'); ax2.legend(fontsize=8, loc='upper right')

    axes[1].semilogx(est_B, est_val, 'o-', label='B 个样本估得分的代入值')
    axes[1].axhline(true_sq, color='k', ls='--', label='真值 E||score||^2')
    axes[1].axhline(np.mean(tg ** 2), color='r', ls=':', label='J_CSM（单样本无偏）')
    axes[1].set_xlabel('每个测试点用的 x0 个数 B')
    axes[1].set_ylabel('theta=0 处的损失值')
    axes[1].set_title('得分匹配要估出比值，条件得分匹配不用')
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_10_score_matching_conditional.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
