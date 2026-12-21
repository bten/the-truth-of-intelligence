# -*- coding: utf-8 -*-
"""
初始化方法中非方阵的维度平均策略思考

参考：苏剑林《初始化方法中非方阵的维度平均策略思考》
      https://spaces.ac.cn/archives/8725

对 W in R^{m x n}（输入 m 维、输出 n 维），两个方向各提一个要求：
  前向保二阶矩：m * E[w^2] = 1  =>  var = 1/m
  反向保二阶矩：n * E[w^2] = 1  =>  var = 1/n
m != n 时二者冲突，于是要先约定一个"平均维度" D，再取 var = 1/D：
  * 代数平均（Xavier）：D_a = (m+n)/2
  * 几何平均：D_g = sqrt(mn)。对复合层 y = x W1 W2（W1 in R^{m x n}, W2 in R^{n x m}），
    前向方差因子为 m*n*var^2 = mn/D^2，要它等于 1 只能 D = sqrt(mn)。
  * 二次平均：min_t (mt-1)^2 + (nt-1)^2 得 t = (m+n)/(m^2+n^2)，即 D_q = (m^2+n^2)/(m+n)。
  由均方 >= 算术 >= 几何，有 D_q >= D_a >= D_g。

运行：python ch06_fan_average_init.py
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


def dims(m, n):
    return {
        '代数平均 (Xavier)': (m + n) / 2,
        '几何平均': np.sqrt(m * n),
        '二次平均': (m * m + n * n) / (m + n),
    }


def block_factor(m, n, D, reps=40, seed=0):
    """
    单块方差倍率：y = X W1 W2，X 行正交（||y||_F^2 = ||W1W2||_F^2），
    倍率 = ||W1W2||_F^2 / ||X||_F^2，理论值 = mn/D^2。
    """
    acc = 0.0
    for rep in range(reps):
        rng = np.random.default_rng(seed * 1000 + rep)
        X = np.linalg.qr(rng.normal(size=(m, m)))[0]           # X^T X = I
        W1 = rng.normal(0, np.sqrt(1 / D), size=(m, n))
        W2 = rng.normal(0, np.sqrt(1 / D), size=(n, m))
        Y = X @ W1 @ W2
        acc += np.sum(Y ** 2) / np.sum(X ** 2)
    return acc / reps


def main():
    m, n = 128, 512
    D = dims(m, n)
    d_a, d_g, d_q = D['代数平均 (Xavier)'], D['几何平均'], D['二次平均']
    print(f'[平均维度] m={m}, n={n}: ' + '，'.join(f'{k} D={v:.2f}' for k, v in D.items()))
    print(f'           二次 >= 代数 >= 几何？ {d_q >= d_a >= d_g}；'
          f'顺序 {d_q:.1f} >= {d_a:.1f} >= {d_g:.1f}')

    # 二次平均的 t 是否确实是 (m+n)/(m^2+n^2)
    ts = np.linspace(1e-4, 1e-2, 400001)
    obj = (m * ts - 1) ** 2 + (n * ts - 1) ** 2
    t_star = (m + n) / (m * m + n * n)
    print(f'[二次平均] 网格最优 t = {ts[np.argmin(obj)]:.6f}，解析值 (m+n)/(m^2+n^2) = {t_star:.6f}')

    # 复合层每块的方差因子 mn/D^2（理论）与单块实测
    for k, v in D.items():
        theory = m * n / v ** 2
        meas = block_factor(m, n, v)
        print(f'[复合块] {k}: 理论 mn/D^2 = {theory:.4f}，单块实测 {meas:.4f}，'
              f'10 块累积（理论）{theory ** 10:.4f}')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    ns = np.arange(64, 2049, 32)
    for k, fn in [('代数平均 (Xavier)', lambda mm, nn: (mm + nn) / 2),
                  ('几何平均', lambda mm, nn: np.sqrt(mm * nn)),
                  ('二次平均', lambda mm, nn: (mm * mm + nn * nn) / (mm + nn))]:
        factors = [m * nn / fn(m, nn) ** 2 for nn in ns]
        ax.plot(ns, factors, lw=1.6, label=k)
    ax.axhline(1.0, color='k', ls='--', lw=1, label='目标 1')
    ax.set_xlabel(f'输出维度 n（固定输入维度 m={m}）')
    ax.set_ylabel(r'复合块前向方差因子 $mn/D^2$')
    ax.set_title('只有几何平均能让复合块前后二阶矩不变')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    blocks = np.arange(1, 15)
    for k, v in D.items():
        theory = m * n / v ** 2
        ax.semilogy(blocks, theory ** blocks, '-', lw=1.5, label=k + f'（理论 {theory:.2f}$^k$）')
        ax.semilogy([1], [block_factor(m, n, v)], 'o', color='black', ms=5)
    ax.set_xlabel('复合块个数')
    ax.set_ylabel('输出 / 输入二阶矩')
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
    ax.set_yticklabels(['1e-6', '1e-4', '1e-2', '1'])
    ax.set_title(r'代数平均每块乘一个 $4mn/(m+n)^2=0.64$')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_fan_average_init.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_fan_average_init.png')


if __name__ == '__main__':
    main()
