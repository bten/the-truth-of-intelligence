# -*- coding: utf-8 -*-
"""
从 ReFlow 到 WGAN-GP：同一条直线插值，既可当流匹配的回归目标，又可当梯度惩罚
  - ReFlow: x_t=(1-t)x_0+t x_1，学 v_phi 回归 x_1-x_0，损失 = 0.5||v||^2 - <v, x_1-x_0> + const
  - 令 v=grad D，则 <v, x_1-x_0> = dD/dt；对 t 平均后由微积分基本定理 = D(x_1)-D(x_0)
  - 于是损失 = 0.5||grad D||^2 - D(x_1)+D(x_0)：以 0 为中心的 WGAN-GP 判别器损失
  - 生成器单步：min ||g_theta(z)-g(z)-eps*grad D(g(z))||^2 的梯度 = -2eps*grad_theta D(g_theta(z))

参考：苏剑林《生成扩散模型漫谈（二十）：从ReFlow到WGAN-GP》
      https://spaces.ac.cn/archives/9668

运行：python ch10_reflow_wgangp.py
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

D_IN, D_H, D_OUT = 2, 4, 2


def Dfun(x):
    """标量判别器：二次型，梯度即 x，便于手算对照。"""
    return 0.5 * (x ** 2).sum(-1)


def gradD(x):
    return x


def gfun(theta, z):
    """生成器 g_theta: 2 -> 4 -> 2，tanh 隐层。"""
    W1 = theta[:D_IN * D_H].reshape(D_IN, D_H)
    b1 = theta[D_IN * D_H:D_IN * D_H + D_H]
    W2 = theta[D_IN * D_H + D_H:D_IN * D_H + D_H + D_H * D_OUT].reshape(D_H, D_OUT)
    b2 = theta[D_IN * D_H + D_H + D_H * D_OUT:]
    h = np.tanh(z @ W1 + b1)
    return h @ W2 + b2, h


def gen_grad(theta, z, gbar):
    """E[gbar^T dg/dtheta]，返回与 theta 同形状的向量（不取平均）。"""
    W1 = theta[:D_IN * D_H].reshape(D_IN, D_H)
    b1 = theta[D_IN * D_H:D_IN * D_H + D_H]
    W2 = theta[D_IN * D_H + D_H:D_IN * D_H + D_H + D_H * D_OUT].reshape(D_H, D_OUT)
    h = np.tanh(z @ W1 + b1)
    g = h @ W2 + theta[D_IN * D_H + D_H + D_H * D_OUT:]
    dW2 = h.T @ gbar
    db2 = gbar.sum(0)
    dh = (gbar @ W2.T) * (1 - h ** 2)
    dW1 = z.T @ dh
    db1 = dh.sum(0)
    return np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2])


def main():
    rng = np.random.default_rng(0)
    n_par = D_IN * D_H + D_H + D_H * D_OUT + D_OUT
    theta_t = rng.normal(scale=0.3, size=n_par)
    z = rng.normal(size=(4096, D_IN))
    eps = 0.1

    g_t, _ = gfun(theta_t, z)
    v_t = gradD(g_t)                                  # v = grad D 是文章的核心假设

    # ---------- 1. 单步更新的梯度等价 ----------
    def L_step(th):
        g, _ = gfun(th, z)
        return ((g - g_t - eps * v_t) ** 2).sum(1).mean()

    def L_gan(th):
        g, _ = gfun(th, z)
        return -Dfun(g).mean()

    fd = np.zeros(n_par); fd2 = np.zeros(n_par); h = 1e-6
    for i in range(n_par):
        e = np.zeros(n_par); e[i] = h
        fd[i] = (L_step(theta_t + e) - L_step(theta_t - e)) / (2 * h)
        fd2[i] = (L_gan(theta_t + e) - L_gan(theta_t - e)) / (2 * h)
    gbar = -2 * eps * v_t
    analytic = gen_grad(theta_t, z, gbar) / len(z)
    print('单步损失梯度 vs -2eps*grad D(g)：最大相对误差 %.3e'
          % (np.abs(fd - analytic).max() / np.abs(analytic).max()))

    print('两者与 -D(g) 的梯度之比（应为 2eps=%.1f）：%.6f'
          % (2 * eps, (fd / fd2).mean()))

    # ---------- 2. dD/dt 的路径平均等于端点差 ----------
    x0 = rng.normal(size=(20000, 2)) * 0.5
    x1 = rng.normal(size=(20000, 2)) * 0.5 + 1.0
    ts = rng.uniform(0, 1, (20000, 64))
    xt = (1 - ts[..., None]) * x0[:, None, :] + ts[..., None] * x1[:, None, :]
    dDdt = (gradD(xt) * (x1 - x0)[:, None, :]).sum(-1)      # 每个 t 一条
    per_t = dDdt.mean(0)                                   # 对 t 平均后再对样本平均
    dD = Dfun(x1) - Dfun(x0)
    print('E_t[dD/dt] 与 D(x1)-D(x0) 的平均差：%.3e（逐 t 的标准差 %.3f）'
          % (abs(per_t.mean() - dD.mean()), dDdt.std(0).mean()))

    # ---------- 3. 多步更新时两种损失开始分道 ----------
    def run(loss, steps, lr):
        th = theta_t.copy()
        for _ in range(steps):
            g = np.zeros(n_par)
            for i in range(n_par):
                e = np.zeros(n_par); e[i] = h
                g[i] = (loss(th + e) - loss(th - e)) / (2 * h)
            th = th - lr * g
        return th

    dist = []
    for k in [1, 2, 5, 10, 20]:
        a = run(L_step, k, 0.05 / (2 * eps))     # 梯度差 2eps 倍，学习率相应除回去
        b = run(L_gan, k, 0.05)
        va, _ = gfun(a, z)
        vb, _ = gfun(b, z)
        dist.append(np.sqrt(((va - vb) ** 2).sum(1).mean()))
    print('多步更新后两生成器的样本均方距离：%s'
          % ', '.join('%d步:%.3e' % (k, d) for k, d in zip([1, 2, 5, 10, 20], dist)))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(ts[0], dDdt[0], 'o', ms=3, alpha=0.6, label='单个 t 上的 dD/dt')
    axes[0].axhline(dD[0], color='k', lw=1.5, label='D(x1)-D(x0)')
    axes[0].axhline(dDdt[0].mean(), color='r', lw=1.5, ls='--',
                    label='对 t 的平均')
    axes[0].set_xlabel('插值时刻 t')
    axes[0].set_ylabel('dD/dt')
    axes[0].set_title('逐点差异很大，路径平均恰好落在端点差上')
    axes[0].legend(fontsize=9)

    axes[1].semilogy([1, 2, 5, 10, 20], dist, 'o-', color='tab:red')
    axes[1].set_xlabel('生成器连续更新步数')
    axes[1].set_ylabel('样本均方距离')
    axes[1].set_title('单步等价，多步分道（等价性只在一阶成立）')
    axes[1].grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_10_reflow_wgangp.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
