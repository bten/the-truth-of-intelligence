# -*- coding: utf-8 -*-
"""
梯度流：探索通向最小值之路
  - 隐式（近端）格式：x_{t+1} = argmin_x ||x-x_t||^2/(2a) + f(x)，
    对 f 在 x_t 处作一阶展开后恰好给出 x_t - a*grad f(x_t)
  - 连续极限：dx/dt = -grad f(x)，且 df/dt = -||grad f||^2
  - 把正则项换成 KL 散度即自然梯度；换成 Wasserstein 距离即概率空间的梯度流，
    对（逆）KL 散度得到 Fokker-Planck 方程与 SDE dx = grad log p dt + sqrt(2) dw

参考：苏剑林《梯度流：探索通向最小值之路》
      https://spaces.ac.cn/archives/9660

运行：python ch06_gradient_flow.py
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

EIG = np.array([0.2, 0.5, 1.0, 2.0, 4.0, 8.0])
A = np.diag(EIG)
X0 = np.ones(EIG.size)


def f(x):
    return 0.5 * x @ A @ x


def grad(x):
    return A @ x


def prox(xt, a):
    """精确近端点：min ||x-xt||^2/(2a) + f(x) 的解。"""
    return np.linalg.solve(np.eye(A.shape[0]) + a * A, xt)


def euler(a, T, x0=X0):
    x, n = x0.copy(), int(round(T / a))
    hist = [x.copy()]
    for _ in range(n):
        x = x - a * grad(x)
        hist.append(x.copy())
    return np.array(hist)


def main():
    # 1. 一阶展开后的近端问题解正是梯度下降；精确近端点与它只差 O(a)
    a = 0.1
    gd = X0 - a * grad(X0)
    res_lin = (gd - X0) / a + grad(X0)          # 线性化目标的一阶条件
    print('线性化近端目标在 x-a*grad 处的最优性残差 %.3e' % np.max(np.abs(res_lin)))
    p_ex = prox(X0, a)
    res_ex = (p_ex - X0) / a + grad(p_ex)       # 精确近端点的最优性条件
    print('精确近端点的最优性残差 %.3e' % np.max(np.abs(res_ex)))

    for aa in [0.2, 0.05, 0.01]:
        pe = prox(X0, aa)
        d = np.linalg.norm(pe - (X0 - aa * grad(X0))) / np.linalg.norm(pe)
        print(f'  a={aa:<6} 精确近端点与显式 GD 的相对差 {d:.3e}')

    # 2. 连续极限：欧拉离散误差与步长同阶
    T = 2.0
    exact = np.exp(-EIG * T) * X0
    print('\n欧拉离散误差（T=2）：')
    errs = []
    for n in [20, 40, 80, 160, 320]:
        a = T / n
        err = np.linalg.norm(euler(a, T)[-1] - exact) / np.linalg.norm(exact)
        errs.append(err)
        print(f'  步长 {a:.4f}  相对误差 {err:.4e}')
    slope = np.polyfit(np.log([T / n for n in [20, 40, 80, 160, 320]]),
                       np.log(errs), 1)[0]
    print(f'误差对步长的双对数斜率 {slope:.3f}（理论 1）')

    # 3. 能量恒等式 df/dt = -||grad f||^2
    a = 0.002
    hist = euler(a, 0.2)
    lhs = np.diff([f(x) for x in hist]) / a
    rhs = -np.array([grad(x) @ grad(x) for x in hist[:-1]])
    print(f'\n能量恒等式 df 的相对误差 {np.max(np.abs(lhs - rhs)) / np.max(np.abs(rhs)):.3e}'
          f'（随步长 {a} 线性缩小）')

    # 4. 自然梯度：正则项换成 KL 相当于用 Fisher 矩阵预条件
    x = X0.copy()
    steps = 0
    while np.linalg.norm(x - np.zeros_like(x)) / np.linalg.norm(X0) > 1e-6:
        x = x - 0.1 * grad(x)
        steps += 1
    print(f'普通梯度下降到达 1e-6 需要 {steps} 步；自然梯度（F=A）只需 1 步')

    # 5. 逆 KL 散度的 Wasserstein 梯度流给出 OU 过程的 SDE
    s, dt, m = 0.7, 0.01, 20000
    rng = np.random.default_rng(0)
    x = rng.normal(size=m) * s
    for _ in range(3000):
        x = x - (x / s ** 2) * dt + np.sqrt(2 * dt) * rng.normal(size=m)
    print(f'Fokker-Planck 稳态方差 {np.var(x):.4f}（理论 s^2={s**2:.4f}）')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for a in [0.2, 0.05, 0.01]:
        h = euler(a, 2.0)
        ax.semilogy(np.arange(len(h)) * a, [np.linalg.norm(x - exact) for x in h],
                    label=f'步长 {a}')
    ax.set_xlabel('虚拟时间 t')
    ax.set_ylabel('与精确梯度流的距离')
    ax.set_title('梯度流是梯度下降的 $\\alpha\\to0$ 极限')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    for i in [0, 2, 5]:
        ax.plot(np.linspace(0, 2, 200), np.exp(-EIG[i] * np.linspace(0, 2, 200)) * X0[i],
                label=f'解析 $e^{{-\\lambda t}}$，$\\lambda$={EIG[i]}')
        h = euler(0.05, 2.0)
        ax.plot(np.linspace(0, 2, len(h)), h[:, i], '--', lw=1)
    ax.set_xlabel('虚拟时间 t')
    ax.set_ylabel('坐标值')
    ax.set_title('每个坐标按 $e^{-\\lambda_i t}$ 独立衰减')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_gradient_flow.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_gradient_flow.png')


if __name__ == '__main__':
    main()
