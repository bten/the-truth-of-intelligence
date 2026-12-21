# -*- coding: utf-8 -*-
"""
Tiger：一个“抠”到极致的优化器
  - Tiger = Lion 在 beta1 = beta2 = beta 时的特例：
        m_t = beta*m_{t-1} + (1-beta)*g_t
        theta_t = theta_{t-1} - eta_t*[sign(m_t) + lambda*theta_{t-1}]
  - 学习率按参数 RMS 缩放后，相对更新量 ||d theta||/||theta|| 恒等于 alpha_t，
    与参数尺度无关（尺度不变性）
  - 更新量只用动量，故梯度累积可以“内置”进 beta，完全等价于用批平均梯度
  - 全 FP16 可行：sign 只会是 +-1，只要学习率不小于 6e-8 就不会下溢

参考：苏剑林《Tiger：一个“抠”到极致的优化器》
      https://spaces.ac.cn/archives/9512

运行：python ch06_tiger_optimizer.py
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

FP16_MIN_NORMAL = 6.1e-8


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def relative_update(theta, alpha, lam):
    """eta = alpha * RMS(theta)，u = sign(m) + lambda*theta。"""
    eta = alpha * rms(theta)
    u = np.sign(np.ones_like(theta)) + lam * theta
    return np.linalg.norm(eta * u) / np.linalg.norm(theta)


def accumulate(k, beta, grads):
    """把 k 个微批的梯度累积内置进动量，返回块末动量。"""
    m, coef = 0.0, np.zeros_like(grads[0])
    for i, g in enumerate(grads):
        chi = 1.0 if (i + 1) % k == 0 else 0.0
        m = ((beta - 1.0) * chi + 1.0) * m + (1.0 / k) * (1.0 - beta) * g
    return m


def run(optimizer, theta0, A, eta, steps, beta=0.9):
    """optimizer='tiger' 用 sign(m) 更新，否则退化为普通梯度下降。"""
    theta = theta0.copy()
    m = np.zeros_like(theta)
    hist = [theta.copy()]
    for _ in range(steps):
        g = A @ theta
        if optimizer == 'tiger':
            m = beta * m + (1 - beta) * g
            theta = theta - eta * np.sign(m)
        else:
            theta = theta - eta * g
        hist.append(theta.copy())
    return np.array(hist)


def main():
    rng = np.random.default_rng(0)
    k = 512
    theta = rng.normal(size=k) * 0.036          # RMS ≈ 0.036
    alpha, lam = 1e-3, 1e-2

    ratio = relative_update(theta, alpha, lam)
    theory = alpha * np.sqrt(1 + 2 * lam * theta.mean() + (lam * rms(theta)) ** 2)
    print(f'RMS(theta) = {rms(theta):.4f}，相对更新量 = {ratio:.10f}')
    print(f'理论 alpha*sqrt(1+2*lambda*mean+(lambda*RMS)^2) = {theory:.10f}，'
          f'相对误差 {abs(ratio - theory) / theory:.2e}')

    # 梯度累积的等价性：块末动量是对块内梯度的加权平均
    k_acc, beta = 4, 0.9
    gs = [rng.normal(size=k) for _ in range(k_acc)]
    m_trick = accumulate(k_acc, beta, gs)
    m_weighted = (1 - beta) / k_acc * (beta * np.sum(gs[:-1], axis=0) + gs[-1])
    m_uniform = (1 - beta) * np.mean(gs, axis=0)
    print(f'\n梯度累积 {k_acc} 个微批：与加权平均形式的最大偏差 '
          f'{np.max(np.abs(m_trick - m_weighted)):.3e}')
    print(f'与“批平均梯度”动量的相对偏差 '
          f'{np.linalg.norm(m_trick - m_uniform) / np.linalg.norm(m_uniform):.3f}'
          f'（只把最后一批的权重提高了 1/beta 倍）')
    print(f'推荐滑动率：CV {0.5*(0.9+0.99):.3f}，NLP {0.5*(0.95+0.98):.3f}')
    # 全 FP16 的表示范围：学习率不小于最小正规数即可
    eta_min = alpha * rms(theta)
    print(f'\nFP16 最小正规数 {FP16_MIN_NORMAL:.1e}；alpha*RMS(theta) = {eta_min:.2e}')

    # 消失 token 的动量：符号不衰减
    T = 200
    m_hist = beta ** np.arange(1, T + 1)
    step_hist = np.ones(T)
    print(f'\n无梯度 {T} 步后动量 {m_hist[-1]:.3e}，但 |sign(m)| 仍为 {step_hist[-1]:.0f}')

    # 各向异性二次型上的速度对比
    A = np.diag([1.0, 100.0])
    th0 = np.ones(2)
    h_tiger = run('tiger', th0, A, 0.01, 400)
    h_sgd = run('sgd', th0, A, 0.01, 400)

    def first_below(h, tol=0.05):
        return [int(np.argmax(np.abs(h[:, i]) < tol)) for i in range(h.shape[1])]

    print(f'到达 |theta_i|<0.05 的步数：Tiger {first_below(h_tiger)}，'
          f'SGD {first_below(h_sgd)}')

    # 第一步各分量的更新幅度：sign 让它们完全相同
    k2 = 20
    A2 = np.diag(np.logspace(-1, 1.5, k2))
    t0 = np.ones(k2)
    d_tiger = np.abs(run('tiger', t0, A2, 0.01, 1)[1] - t0)
    d_sgd = np.abs(run('sgd', t0, A2, 0.01, 1)[1] - t0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.semilogy(np.arange(1, T + 1), m_hist, label=r'$|m_t|$（指数衰减）')
    ax.plot(np.arange(1, T + 1), step_hist, '--', label=r'$|\Delta\theta_t|/\eta$（不衰减）')
    ax.axhline(FP16_MIN_NORMAL, color='k', ls=':', lw=1, label='FP16 最小正规数')
    ax.set_xlabel('无梯度步数')
    ax.set_ylabel('幅度')
    ax.set_title('sign 让更新量免于随动量衰减')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.bar(np.arange(k2) - 0.2, d_tiger, width=0.4, label='Tiger')
    ax.bar(np.arange(k2) + 0.2, d_sgd, width=0.4, label='SGD')
    ax.set_yscale('log')
    ax.set_xlabel('坐标编号（按曲率从小到大排列）')
    ax.set_ylabel(r'第一步的 $|\Delta\theta_i|$')
    ax.set_title('Tiger 对所有分量一视同仁，SGD 按曲率厚此薄彼')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis='y', which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_tiger_optimizer.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_tiger_optimizer.png')


if __name__ == '__main__':
    main()
