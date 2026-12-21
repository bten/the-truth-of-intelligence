# -*- coding: utf-8 -*-
"""
第 10 章 10.81 前沿进展：从零直达 WGAN-GP——把 Lipschitz 约束写成梯度惩罚

内容：
  1. 一维高斯 p=N(0,1)、q=N(3,1)，理论 W1 = |mu_p - mu_q| = 3，
     最优 1-Lipschitz 判别器 D*(x) = -x（梯度范数处处为 1）。
  2. 线性判别器 D_a(x) = -a x 下，梯度惩罚目标为
         max_a  3a - lambda (a - 1)^2
     其闭式解 a* = 1 + 3/(2 lambda)，软约束使估计距离 3a* 略高于真值。
  3. 用固定特征 phi(x)=[x, tanh(1.5x), tanh(1.5(x-3))] 的线性判别器
     D(x)=w·phi(x) 做梯度下降，比较 lambda=0（无约束）与 lambda>0（WGAN-GP）：
     无约束时梯度范数随训练步数无界增长；有惩罚时真假连线上的梯度范数
     被压向 1，估计出的 W1 接近 3。
  4. 经验 W1 用一维排序公式 mean|sort(p)-sort(q)| 独立核对。

参考：苏剑林《互怼的艺术：从零直达WGAN-GP》
      https://spaces.ac.cn/archives/4439

运行：python ch10_wgangp_gp.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(4439)

MU_P, MU_Q, SIGMA = 0.0, 3.0, 1.0
N_SAMPLE = 8192
p_samples = rng.normal(MU_P, SIGMA, N_SAMPLE)   # 真实分布
q_samples = rng.normal(MU_Q, SIGMA, N_SAMPLE)   # 生成分布

W1_TRUE = abs(MU_Q - MU_P)


# ----------------------------------------------------------------------
# 特征与判别器
# ----------------------------------------------------------------------
def phi(x):
    """固定特征：[x, tanh(1.5x), tanh(1.5(x-3))]。"""
    x = np.asarray(x, dtype=float)
    return np.stack([x, np.tanh(1.5 * x), np.tanh(1.5 * (x - 3.0))], axis=-1)


def dphi(x):
    """phi 对 x 的导数。"""
    x = np.asarray(x, dtype=float)
    c1 = 1.5 / np.cosh(1.5 * x) ** 2
    c2 = 1.5 / np.cosh(1.5 * (x - 3.0)) ** 2
    return np.stack([np.ones_like(x), c1, c2], axis=-1)


def critic(w, x):
    return phi(x) @ w


def grad_critic(w, x):
    return dphi(x) @ w


def train_critic(lam, steps=6000, lr=0.03, batch=512, seed=0):
    """最小化 E_q[D] - E_p[D] + lam * E[(|D'|-1)^2]。"""
    rng_local = np.random.default_rng(seed)
    w = np.zeros(3)
    m = np.zeros(3)
    v = np.zeros(3)
    beta1, beta2 = 0.9, 0.999
    history = []
    for t in range(1, steps + 1):
        ip = rng_local.integers(0, N_SAMPLE, batch)
        iq = rng_local.integers(0, N_SAMPLE, batch)
        xp, xq = p_samples[ip], q_samples[iq]
        eps = rng_local.uniform(size=batch)
        xh = eps * xq + (1.0 - eps) * xp

        g = grad_critic(w, xh)
        # d/dw [E_q D - E_p D] + lam * d/dw E[(|g|-1)^2]
        gw = (phi(xq).mean(0) - phi(xp).mean(0)
              + lam * (2.0 * (np.abs(g) - 1.0) * np.sign(g)) @ dphi(xh) / batch)
        m = beta1 * m + (1 - beta1) * gw
        v = beta2 * v + (1 - beta2) * gw ** 2
        mh = m / (1 - beta1 ** t)
        vh = v / (1 - beta2 ** t)
        w -= lr * mh / (np.sqrt(vh) + 1e-8)

        if t % 200 == 0:
            history.append((t, float(np.mean(critic(w, p_samples))
                                     - np.mean(critic(w, q_samples)))))
    return w, np.array(history)


# ----------------------------------------------------------------------
# 1. 线性判别器的闭式解与网格核对
# ----------------------------------------------------------------------
print("=== 1. 线性判别器 D_a(x) = -a x 的软约束偏差 ===")
print(f"理论 W1 = |{MU_P} - {MU_Q}| = {W1_TRUE:.6f}")
print(f"经验 W1（一维排序公式）= "
      f"{np.mean(np.abs(np.sort(p_samples) - np.sort(q_samples))):.6f}")

a_grid = np.linspace(0.0, 4.0, 400001)
for lam in [1.0, 10.0, 100.0, 1000.0]:
    a_star = 1.0 + W1_TRUE / (2.0 * lam)
    obj = W1_TRUE * a_grid - lam * (a_grid - 1.0) ** 2
    a_num = a_grid[np.argmax(obj)]
    print(f"lambda={lam:7.1f}: 闭式 a*={a_star:.6f}, 网格 argmax={a_num:.6f}, "
          f"估计 W1={W1_TRUE * a_star:.6f}（高估 {100 * (a_star - 1):.2f}%）")

# ----------------------------------------------------------------------
# 2. 固定特征判别器：无约束 vs 梯度惩罚
# ----------------------------------------------------------------------
print("\n=== 2. 固定特征判别器：无约束与 WGAN-GP 的对照 ===")
x_line = np.linspace(MU_P, MU_Q, 2001)          # 真假样本之间的连线
eps_eval = np.linspace(0.0, 1.0, 2001)
critics = {}
for lam in [0.0, 10.0, 100.0]:
    w, hist = train_critic(lam, seed=int(10 * lam) + 7)
    g_line = np.abs(grad_critic(w, x_line))
    w1_est = float(np.mean(critic(w, p_samples)) - np.mean(critic(w, q_samples)))
    critics[lam] = (w, hist, g_line, w1_est)
    print(f"lambda={lam:6.1f}: w={np.array2string(w, precision=4)}, "
          f"max|D'|={g_line.max():9.4f}, mean|D'|={g_line.mean():8.4f}, "
          f"估计 W1={w1_est:8.4f}, 误差={abs(w1_est - W1_TRUE):8.4f}")

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

ax = axes[0]
xg = np.linspace(-2.5, 5.5, 1200)
ax.plot(xg, -xg, 'k--', lw=1.4, label=r'optimal $D^*(x)=-x$')
for lam, color in [(10.0, 'tab:orange'), (100.0, 'tab:blue')]:
    w = critics[lam][0]
    ax.plot(xg, critic(w, xg), color=color, lw=2.0,
            label=fr'GP critic, $\lambda={lam:g}$')
ax.set_xlabel('x')
ax.set_ylabel('D(x)')
ax.set_title('(a) Critic learned with gradient penalty')
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

ax = axes[1]
for lam, color in [(0.0, 'tab:red'), (10.0, 'tab:orange'), (100.0, 'tab:blue')]:
    g_line = critics[lam][2]
    ax.semilogy(x_line, np.maximum(g_line, 1e-6), color=color, lw=2.0,
                label=fr'$\lambda={lam:g}$ (mean {g_line.mean():.2f})')
ax.axhline(1.0, color='k', ls='--', lw=1.2, label='Lipschitz bound 1')
ax.set_xlabel('interpolation x between real and fake')
ax.set_ylabel(r"$|D'(x)|$")
ax.set_title('(b) Gradient norm on the real-fake line')
ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=8.5)

fig.tight_layout()
out = os.path.join(HERE, 'fig_05_10_wgangp_gp.png')
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"\n图片已保存: {out}")
