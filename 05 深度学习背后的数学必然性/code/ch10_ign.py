# -*- coding: utf-8 -*-
"""
幂等生成网络IGN：判别与生成合二为一之后，损失的"值"没变，"梯度"变了
  - 线性生成器 G(x)=w x+b，数据 x~N(mu,sigma^2)，噪声 z~N(0,1)
  - IGN 三项损失 L = A - B_out + B_in，其中 A=||G(x)-x||^2，B=||G(G(z))-G(z)||^2
  - 停止梯度只改梯度不改前向值，故 L(w,b) 恒等于 A(w,b)
  - 但真实下探方向是伪梯度 g = dA - d_out B + d_in B，它与 dA 相差 -2(w-1)w
  - 线性族的不动点：w=1（不稳定）与 w=sigma^2（稳定）

参考：苏剑林《幂等生成网络IGN：试图将判别和生成合二为一的GAN》
      https://spaces.ac.cn/archives/9969

运行：python ch10_ign.py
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

S2, MU = 0.36, 0.0          # 数据方差与均值


def A(w, b, wp=None, bp=None):
    """真实样本上的重构损失 E||G(x)-x||^2；后两个参数只为统一差分接口而存在。"""
    return (w - 1) ** 2 * (S2 + MU ** 2) + 2 * (w - 1) * b * MU + b ** 2


def B_out(w, b, wp, bp):
    """E||G_phi(G_phi'(z))-G_phi'(z)||^2，只对第一组参数求导（判别器通道）。"""
    return (w - 1) ** 2 * (wp ** 2 + bp ** 2) + 2 * (w - 1) * b * bp + b ** 2


def B_in(w, b, wp, bp):
    """同一表达式，但只对第二组参数求导（生成器通道）。"""
    return (wp - 1) ** 2 * (w ** 2 + b ** 2) + 2 * bp * (wp - 1) * b + bp ** 2


def L_value(w, b):
    """三项损失的前向值：两条 stop_gradient 通道在数值上互相抵消。"""
    return A(w, b) - B_out(w, b, w, b) + B_in(w, b, w, b)


def grad_ign(w, b):
    """伪梯度 g = dA - d_out B + d_in B，在 wp=w, bp=b 处取值。"""
    gw = 2 * (w - 1) * (S2 + MU ** 2) + 2 * b * MU \
        - (2 * (w - 1) * (w ** 2 + b ** 2) + 2 * b * b) \
        + 2 * (w - 1) ** 2 * w
    gb = 2 * (w - 1) * MU + 2 * b * (w - 1) ** 2
    return gw, gb


def grad_mse(w, b):
    """普通自编码器的梯度 dA。"""
    return 2 * (w - 1) * (S2 + MU ** 2) + 2 * b * MU, 2 * (w - 1) * MU + 2 * b


def num_partial(f, w0, b0, h=1e-6):
    """对 (w,b) 做中心差分，第二组参数冻结在 (w0,b0)。"""
    gw = (f(w0 + h, b0, w0, b0) - f(w0 - h, b0, w0, b0)) / (2 * h)
    gb = (f(w0, b0 + h, w0, b0) - f(w0, b0 - h, w0, b0)) / (2 * h)
    return gw, gb


def train(mode, steps=400, eta=0.2, w0=0.6, b0=0.0):
    """mode='mse' 走 dA，mode='ign' 走伪梯度；返回参数轨迹。"""
    w, b = w0, b0
    traj = [(w, b, A(w, b))]
    for _ in range(steps):
        gw, gb = grad_mse(w, b) if mode == 'mse' else grad_ign(w, b)
        w, b = w - eta * gw, b - eta * gb
        traj.append((w, b, A(w, b)))
    return np.array(traj)


def main():
    rng = np.random.default_rng(0)

    # ---------- 1. 三项损失的值恒等于重构损失 ----------
    wv = rng.uniform(-1, 2, 2000)
    bv = rng.uniform(-1, 1, 2000)
    gap = max(abs(L_value(w, b) - A(w, b)) for w, b in zip(wv, bv))
    print('三项损失值与重构损失之差的最大绝对值：%.3e' % gap)

    # ---------- 2. 伪梯度公式 vs 冻结副本的有限差分 ----------
    err = 0.0
    for w, b in zip(wv[:200], bv[:200]):
        gw, gb = grad_ign(w, b)
        gwn = num_partial(A, w, b)[0] - num_partial(B_out, w, b)[0] + num_partial(B_in, w, b)[0]
        gbn = num_partial(A, w, b)[1] - num_partial(B_out, w, b)[1] + num_partial(B_in, w, b)[1]
        err = max(err, abs(gw - gwn), abs(gb - gbn))
    print('伪梯度与数值差分（冻结副本）的最大偏差：%.3e' % err)

    # ---------- 3. 与普通自编码器梯度的差 ----------
    d = [abs(grad_ign(w, 0.0)[0] - grad_mse(w, 0.0)[0] + 2 * (w - 1) * w) for w in wv]
    print('g_IGN-dA 与 -2(w-1)w 的最大偏差：%.3e' % max(d))

    # ---------- 4. 不动点与稳定性 ----------
    roots = np.array([1.0, S2])           # mu=0 时 g_w=2(w-1)(sigma^2-w)
    print('不动点 w：%.6f（dg/dw=%+.4f）与 %.6f（dg/dw=%+.4f）'
          % (roots[0], 2 * (S2 - 1), roots[1], 2 * (1 - S2)))
    print('梯度下降差分形式的稳定性：|1-eta*g\'| ，w=1 -> %.4f，w=%.2f -> %.4f'
          % (abs(1 - 0.2 * 2 * (S2 - 1)), S2, abs(1 - 0.2 * 2 * (1 - S2))))

    # ---------- 5. 两条轨迹 ----------
    mse = train('mse')
    ign = train('ign')
    print('MSE 终点：w=%.6f b=%+.2e A=%.6f' % (mse[-1, 0], mse[-1, 1], mse[-1, 2]))
    print('IGN 终点：w=%.6f b=%+.2e A=%.6f' % (ign[-1, 0], ign[-1, 1], ign[-1, 2]))

    # ---------- 6. 幂等性度量 ----------
    for name, end in (('MSE', mse[-1]), ('IGN', ign[-1])):
        w, b = end[0], end[1]
        idem = (w - 1) ** 2 * (w ** 2 + b ** 2)     # E||G(G(z))-G(z)||^2
        rec = (w - 1) ** 2 * S2 + 2 * (w - 1) * b * MU + b ** 2
        print('%s 终点：E||G(G(z))-G(z)||^2=%.6f，E||G(x)-x||^2=%.6f' % (name, idem, rec))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ws = np.linspace(0.1, 1.25, 400)
    axes[0].plot(ws, A(ws, 0.0), 'k-', lw=2, label='A(w)=E||G(x)-x||^2')
    axes[0].plot([S2, 1.0], [A(S2, 0), A(1.0, 0)], 'o', ms=8, mfc='white', mec='r')
    axes[0].annotate('稳定点 w=0.36', (S2, A(S2, 0)), textcoords='offset points',
                     xytext=(10, 18), color='r')
    axes[0].annotate('不稳定点 w=1', (1.0, 0.0), textcoords='offset points',
                     xytext=(-70, 22), color='r')
    axes[0].set_xlabel('w'); axes[0].set_ylabel('损失值')
    axes[0].set_title('损失值处处等于重构损失，却有两个驻点')
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)

    axes[1].plot(mse[:, 0], 'b-', label='MSE 梯度 dA')
    axes[1].plot(ign[:, 0], 'r-', label='IGN 伪梯度')
    axes[1].axhline(S2, color='r', ls=':', lw=1)
    axes[1].axhline(1.0, color='b', ls=':', lw=1)
    axes[1].set_xlabel('迭代步数'); axes[1].set_ylabel('w')
    axes[1].set_title('同一初始点走向两个不同驻点')
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_10_ign.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
