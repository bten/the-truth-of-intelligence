# -*- coding: utf-8 -*-
"""
隐藏在动量中的梯度累积：少更新几步，效果反而更好？

参考：苏剑林《隐藏在动量中的梯度累积：少更新几步，效果反而更好？》
      https://spaces.ac.cn/archives/8634

核心代数事实：
  记 chi_{t/k} = 1 当且仅当 t 被 k 整除（示性函数），则"每 k 步累积一次梯度"的 SGDM 可以
  不新增任何缓存地写成
      m_t = [(beta-1)*chi_{(t-1)/k} + 1] * m_{t-1} + (1-beta)/k * g_t
      theta_t = theta_{t-1} - chi_{t/k} * alpha_t * m_t
  块末动量 m_{kt} 与"块内梯度取平均"的参考实现完全一致；
  若把 beta 换成 beta~ = 1-(1-beta)/k 并去掉 chi（即每步都更新），由
      beta~^k = (1-(1-beta)/k)^k ≈ beta,   beta~^{i-1} ≈ 1
  可知二者只差一个 O((1-beta)^2) 的相对误差——这就是"累积藏在动量里"的定量含义。

  另外两件事：
  * Adam 的二阶矩 v 因平方而无法严格分拆，只能假设 (mean g)^2 ~ (mean g^2)/k
    （零均值独立噪声下 E[(mean g)^2] = (1/k) E[mean g^2]，恰好差 k 倍），
    所以 v 的偏差校正要写成 beta^{t/k}。
  * 累积 k 步平均梯度把梯度噪声方差降到 1/k，因此"少更新几步"在噪声主导时反而更好。

运行：python ch06_momentum_grad_accum.py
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


def chi(t, k):
    """示性函数：t 是 k 的倍数时为 1。"""
    return 1.0 if t % k == 0 else 0.0


def sgdm_accum(grads, beta=0.9, alpha=0.1, k=4):
    """式(5)(6)：不需要新增梯度的梯度累积版 SGDM。"""
    d = grads.shape[1]
    m = np.zeros(d)
    theta = np.zeros(d)
    ms, ths = [], []
    for t in range(1, grads.shape[0] + 1):
        m = ((beta - 1) * chi(t - 1, k) + 1) * m + (1 - beta) / k * grads[t - 1]
        theta = theta - chi(t, k) * alpha * m
        ms.append(m.copy())
        ths.append(theta.copy())
    return np.array(ms), np.array(ths)


def sgdm_block_reference(grads, beta=0.9, alpha=0.1, k=4):
    """参考实现：块内先对梯度取平均，块末做一次标准 SGDM。"""
    d = grads.shape[1]
    m = np.zeros(d)
    theta = np.zeros(d)
    ms = []
    T = grads.shape[0] // k
    for b in range(T):
        gbar = grads[b * k:(b + 1) * k].mean(axis=0)
        m = beta * m + (1 - beta) * gbar
        theta = theta - alpha * m
        ms.append(m.copy())
    return np.array(ms)


def sgdm_beta_tilde(grads, beta=0.9, alpha=0.1, k=4):
    """把 beta 换成 beta~ = 1-(1-beta)/k，且每步都更新（不改 chi）。"""
    bt = 1 - (1 - beta) / k
    d = grads.shape[1]
    m = np.zeros(d)
    for t in range(grads.shape[0]):
        m = bt * m + (1 - bt) * grads[t]
    return m


def noisy_quadratic_loss(k, seeds=60, steps=400, H=None, noise=1.0, alpha=0.5):
    """
    固定"总梯度采样数"：k=1 时走 steps 步，k 累积时走 steps/k 步（每步用 k 个梯度平均）。
    返回所有随机种子下去噪后的终点损失的均值，用来检验"少更新几步是否更好"。
    """
    d = H.shape[0]
    theta_star = np.ones(d)
    losses = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        theta = np.zeros(d)
        n_upd = steps // k
        for _ in range(n_upd):
            gs = [H @ (theta - theta_star) + noise * rng.normal(size=d) for _ in range(k)]
            g = np.mean(gs, axis=0)
            theta = theta - alpha * g
        losses.append(0.5 * (theta - theta_star) @ H @ (theta - theta_star))
    return float(np.mean(losses))


def main():
    rng = np.random.default_rng(0)
    T, d, k = 2000, 8, 4
    grads = rng.normal(size=(T, d)) * 0.5 + 0.1

    # ---- 1. 块末动量与"块内平均"参考实现完全一致 ----
    m_acc, th_acc = sgdm_accum(grads, k=k)
    m_ref = sgdm_block_reference(grads, k=k)
    m_acc_blocks = m_acc[k - 1::k][:m_ref.shape[0]]
    rel = np.abs(m_acc_blocks - m_ref).max() / np.abs(m_ref).max()
    print(f'[块末动量] 累积写法与块内平均参考实现的最大相对偏差 {rel:.3e}（应为机器精度）')

    # ---- 2. beta~ = 1-(1-beta)/k 的近似：beta~^k 与 beta ----
    for beta in (0.9, 0.999):
        bt = 1 - (1 - beta) / k
        print(f'[beta 替换] beta={beta}: beta~={bt:.6f}, beta~^k={bt**k:.6f}, '
              f'相对偏差 {abs(bt**k-beta)/beta:.2e}')
    m_bt = sgdm_beta_tilde(grads, k=k)
    dev = np.linalg.norm(m_bt - m_acc[-1]) / np.linalg.norm(m_acc[-1])
    print(f'            k=4 末态动量与累积写法的相对偏差 {dev:.3f}（beta~ 版每步更新，块末对齐后仅近似）')

    # ---- 3. Adam 的 v：平均的平方 vs 平方的平均，恰好差 k 倍 ----
    kk = 4
    noise = rng.normal(size=(200000, kk))
    lhs = np.mean(noise.mean(axis=1) ** 2)
    rhs = np.mean((noise ** 2).mean(axis=1)) / kk
    print(f'\n[二阶矩] E[(mean g)^2] = {lhs:.4f}, E[mean g^2]/k = {rhs:.4f}, '
          f'比值 {lhs/rhs:.4f}（零均值噪声下两式只差常数 k）')

    # ---- 4. 少更新几步，效果反而更好：固定总采样数，比较终点损失 ----
    H = np.diag(np.linspace(0.2, 1.0, 6))
    ks = [1, 2, 4, 8]
    los = [noisy_quadratic_loss(k, H=H, alpha=0.4, steps=800) for k in ks]
    print(f'[少更新] 固定 800 次梯度采样，累积 k 步平均后的终点损失：'
          + '，'.join(f'k={k}: {v:.4f}' for k, v in zip(ks, los)))

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.bar([str(k) for k in ks], los, color=['crimson', 'darkorange', 'steelblue', 'seagreen'])
    for i, v in enumerate(los):
        ax.text(i, v * 1.02, f'{v:.4f}', ha='center', fontsize=9)
    ax.set_xlabel('梯度累积步数 k（总采样次数固定为 800）')
    ax.set_ylabel('终点损失')
    ax.set_title('梯度噪声主导时：少更新几步，终点损失更低')
    ax.grid(alpha=0.3, axis='y')

    ax = axes[1]
    t = np.arange(1, T + 1)
    ax.plot(t, np.linalg.norm(m_acc, axis=1), lw=1.2, label=r'累积写法 $\|m_t\|$')
    tt = (np.arange(1, m_ref.shape[0] + 1)) * k
    ax.plot(tt, np.linalg.norm(m_ref, axis=1), 'o', ms=3.5, label='块末平均参考值')
    ax.set_xlabel('步数 t')
    ax.set_ylabel(r'$\|m_t\|$')
    ax.set_title(r'块边界处两种动量严格重合（$k=%d$）' % k)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_momentum_grad_accum.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_momentum_grad_accum.png')


if __name__ == '__main__':
    main()
