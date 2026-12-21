# -*- coding: utf-8 -*-
"""
Google 新搜出的优化器 Lion：效率与效果兼得的“训练狮”
  - Lion：u_t = sign(beta1*m_{t-1} + (1-beta1)*g_t)，
          theta_t = theta_{t-1} - eta_t*(u_t + lambda_t*theta_{t-1})，
          m_t = beta2*m_{t-1} + (1-beta2)*g_t（动量在参数更新之后才更新）
  - 每个分量 |u_i| = 1，故 ||u|| = sqrt(k)，与梯度大小无关：更新方向被“白化”
  - 学习率与衰减率按 Amos 方案配套：alpha_t ~ alpha0*sigma/(kappa*t+1)，
    lambda_t = alpha0/(2*sigma)，sigma 为参数变化尺度

参考：苏剑林《Google新搜出的优化器Lion：效率与效果兼得的“训练狮”》
      https://spaces.ac.cn/archives/9473

运行：python ch06_lion_optimizer.py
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


def lion(A, theta0, eta, steps, b1=0.9, b2=0.99, lam=0.01):
    theta, m = theta0.copy(), np.zeros_like(theta0)
    hist = [theta.copy()]
    for _ in range(steps):
        g = A @ theta
        u = np.sign(b1 * m + (1 - b1) * g)
        theta = theta - eta * (u + lam * theta)
        m = b2 * m + (1 - b2) * g
        hist.append(theta.copy())
    return np.array(hist)


def adamw(A, theta0, eta, steps, b1=0.9, b2=0.999, lam=0.01, eps=1e-8):
    theta, m, v = theta0.copy(), np.zeros_like(theta0), np.zeros_like(theta0)
    hist = [theta.copy()]
    for t in range(1, steps + 1):
        g = A @ theta
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        theta = theta - eta * (m / (1 - b1 ** t) / (np.sqrt(v / (1 - b2 ** t)) + eps)
                               + lam * theta)
        hist.append(theta.copy())
    return np.array(hist)


def sgd(A, theta0, eta, steps):
    theta = theta0.copy()
    hist = [theta.copy()]
    for _ in range(steps):
        theta = theta - eta * (A @ theta)
        hist.append(theta.copy())
    return np.array(hist)


def main():
    # 1. sign 更新量恒为 sqrt(k)
    k = 512
    rng = np.random.default_rng(0)
    g = rng.normal(size=k) * 10.0 ** rng.uniform(-2, 2, size=k)
    print(f'||sign(g)||/sqrt(k) = {np.linalg.norm(np.sign(g)) / np.sqrt(k):.6f}'
          f'（与梯度尺度无关）')

    # 2. sign 与真实梯度的余弦相似度
    gg = rng.normal(size=(200000, 8))
    per = np.mean(np.abs(gg)) / np.sqrt(np.mean(gg ** 2))
    cos = np.sum(np.sign(gg) * gg, axis=1) / (np.sqrt(8) * np.linalg.norm(gg, axis=1))
    print(f'每分量 E|g|/sqrt(E g^2) = {per:.4f}（理论 sqrt(2/pi) = {np.sqrt(2/np.pi):.4f}）')
    print(f'整体 E[cos(sign(g), g)] = {cos.mean():.4f}')

    # 3. Amos 方案给出的学习率与衰减率（BERT base，d=768）
    d, alpha0 = 768, 1.11e-3
    sigma = 1.0 / np.sqrt(d)
    eta0, lam = alpha0 * sigma, alpha0 / (2 * sigma)
    print(f'\nsigma = {sigma:.4f}；eta0 = {eta0:.3e}；lambda = {lam:.4f}')

    # 4. 相对更新量：Lion 随 ||theta|| 增大而自动变小
    norms = np.logspace(-2, 2, 9)
    ratio = eta0 * np.sqrt(d) / norms
    print('||theta|| = 0.01, 1, 100 时的相对更新量 '
          f'{ratio[0]:.4f}, {ratio[4]:.4f}, {ratio[-1]:.6f}')

    # 5. 各向异性二次型上的收敛
    A = np.diag(np.logspace(-2, 1, 20))
    x0 = np.ones(20)
    steps = 800
    h_lion = lion(A, x0, 1e-2, steps)
    h_adam = adamw(A, x0, 1e-2, steps)
    h_sgd = sgd(A, x0, 1e-2, steps)

    def loss(h):
        return np.array([0.5 * x @ A @ x for x in h])

    def smooth(v, w=25):
        return np.convolve(v, np.ones(w) / w, mode='valid')

    print(f'\n{steps} 步后损失：Lion {loss(h_lion)[-1]:.3e}，'
          f'AdamW {loss(h_adam)[-1]:.3e}，SGD {loss(h_sgd)[-1]:.3e}')
    print(f'最平坦方向的坐标：Lion {h_lion[-1][0]:.4f}，'
          f'AdamW {h_adam[-1][0]:.4f}，SGD {h_sgd[-1][0]:.4f}')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for h, name in [(h_lion, 'Lion'), (h_adam, 'AdamW'), (h_sgd, 'SGD')]:
        l = smooth(loss(h))
        ax.semilogy(np.arange(l.size), l, label=name)
    ax.set_xlabel('迭代步数')
    ax.set_ylabel('损失（25 步滑动平均）')
    ax.set_title('sign 更新在各向异性问题上不惧小梯度')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(norms, ratio, 'o-', label=r'Lion: $\eta\sqrt{k}/\|\theta\|$')
    ax.axhline(eta0, ls='--', label=r'AdamW: 相对更新 $\approx\eta$')
    ax.set_xlabel(r'参数模长 $\|\theta\|$')
    ax.set_ylabel(r'相对更新量 $\|\Delta\theta\|/\|\theta\|$')
    ax.set_title('Lion 的更新随参数增长自动收缩')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_lion_optimizer.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_lion_optimizer.png')


if __name__ == '__main__':
    main()
