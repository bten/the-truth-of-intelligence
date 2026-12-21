# -*- coding: utf-8 -*-
"""
测试函数法推导连续性方程与 Fokker-Planck 方程
  - 对任意测试函数 phi：d/dt E[phi(x_t)] = E[v(x_t)·grad phi]            （ODE，连续性方程）
  - 若 x_t 由 dx=v dt + g dw 驱动：再加 0.5 g^2 E[Laplacian phi]         （SDE，F-P 方程）
  - 验证：OU 过程有精确转移核，可与解析的弱形式逐项对照；
          解析高斯解代入 F-P 方程的残差应为机器精度

参考：苏剑林《测试函数法推导连续性方程和Fokker-Planck方程》
      https://spaces.ac.cn/archives/9461

运行：python ch10_test_function_fokker_planck.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

SIG2 = 2.0            # 噪声强度 g^2 = 2，即 0.5*g^2 = 1
T0, DT = 0.4, 0.02


def step(x, h, rng):
    """OU 的精确一步：dx=-x dt + sqrt(2) dw。"""
    return np.exp(-h) * x + np.sqrt(1 - np.exp(-2 * h)) * rng.normal(size=x.shape)


def var_t(t):
    return 1 + np.exp(-2 * t)          # 初值方差 2，平稳方差 1


M0 = np.array([0.5, -0.3])


def mean_t(t):
    return M0 * np.exp(-t)


def phi_exact(name, t):
    """已知高斯解下 E[phi(x_t)] 的解析值，用来给弱形式提供无噪声的左端。"""
    m, v = mean_t(t), var_t(t)
    if name == 'x1':
        return m[0]
    if name == 'x1*x2':
        return m[0] * m[1]
    if name == '||x||^2':
        return 2 * v + (m ** 2).sum()
    return np.exp(-(m ** 2).sum() / (2 * (1 + v))) / (1 + v)


# 测试函数及其梯度、拉普拉斯
TESTS = {
    'x1': (lambda x: x[:, 0], lambda x: np.stack([np.ones(len(x)), np.zeros(len(x))], 1),
           lambda x: np.zeros(len(x))),
    'x1*x2': (lambda x: x[:, 0] * x[:, 1],
              lambda x: np.stack([x[:, 1], x[:, 0]], 1),
              lambda x: np.zeros(len(x))),
    '||x||^2': (lambda x: (x ** 2).sum(1), lambda x: 2 * x,
                lambda x: 4 * np.ones(len(x))),      # 2 维下 Laplacian(x^2+y^2)=4
    'exp(-||x||^2/2)': (lambda x: np.exp(-0.5 * (x ** 2).sum(1)),
                        lambda x: -np.exp(-0.5 * (x ** 2).sum(1))[:, None] * x,
                        lambda x: np.exp(-0.5 * (x ** 2).sum(1)) * ((x ** 2).sum(1) - 2)),
}


def main():
    rng = np.random.default_rng(0)
    N = 2000000
    x = M0 + np.sqrt(2.0) * rng.normal(size=(N, 2))   # 初值 N(M0, 2I)
    for _ in range(int(round(T0 / DT))):
        x = step(x, DT, rng)
    x_mid = step(x, DT / 2, rng)

    print('弱形式的数值核验（OU 过程，t=%.2f，dt=%.3f，N=%d）：' % (T0, DT, N))
    errs = []
    for name, (f, gf, lf) in TESTS.items():
        lhs = (phi_exact(name, T0 + DT) - phi_exact(name, T0)) / DT
        rhs = (-x_mid * gf(x_mid)).sum(1).mean() + SIG2 / 2 * lf(x_mid).mean()
        errs.append(abs(lhs - rhs) / max(abs(lhs), abs(rhs)))
        print('  %-16s：解析 dE/dt=%.6f，蒙特卡洛右端=%.6f，相对误差 %.2e'
              % (name, lhs, rhs, errs[-1]))
    print('  t=%.1f 的方差实测 %.4f（理论 1+e^{-2t}=%.4f）'
          % (T0, x.var(0).mean(), var_t(T0)))

    # ---------- 解析高斯解代入 F-P 方程 ----------
    resid = []
    for t in [0.1, 0.5, 1.0]:
        v = var_t(t); dv = -2 * np.exp(-2 * t)
        xs = np.linspace(-3, 3, 41)
        X, Y = np.meshgrid(xs, xs)
        r2 = X ** 2 + Y ** 2
        p = np.exp(-r2 / (2 * v)) / (2 * np.pi * v)
        dpdt = p * (-dv / v + r2 * dv / (2 * v ** 2))
        div_pv = -2 * p + r2 * p / v
        lap = p * (r2 / v ** 2 - 2 / v)
        resid.append(np.abs(dpdt + div_pv - lap).max() / np.abs(dpdt).max())
    print('解析解代入 F-P 方程的归一化残差：%s'
          % ', '.join('%.2e' % r for r in resid))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ts = np.linspace(0, 3, 200)
    axes[0].plot(ts, var_t(ts), 'b-', label='解析 Var(t)=1+e^{-2t}')
    axes[0].axhline(1.0, color='k', ls=':', lw=1, label='平稳方差 1')
    axes[0].set_xlabel('t'); axes[0].set_ylabel('方差')
    axes[0].set_title('OU 过程在 0.5*g^2=1 时收敛到标准正态')
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)

    axes[1].bar(range(len(errs)), errs, color='tab:red')
    axes[1].set_xticks(range(len(errs)))
    axes[1].set_xticklabels(list(TESTS.keys()), fontsize=8)
    axes[1].set_ylabel('相对误差')
    axes[1].set_title('任意测试函数下弱形式都成立')
    axes[1].set_yscale('log'); axes[1].grid(alpha=0.3, axis='y')
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%.0e' % v))

    plt.tight_layout()
    plt.savefig('fig_05_10_test_function_fokker_planck.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
