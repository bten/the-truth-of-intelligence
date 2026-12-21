# -*- coding: utf-8 -*-
"""
W距离 ≤ 得分匹配：两条 ODE 用同一个初值出发，终点分布的 W2 被"漂移差"的积分压住
  - ODE1: dx/dt = f(x)；ODE2: dy/dt = g(y)
  - 证明的核心：W~2(t)^2 = E||x_t-y_t||^2，对它求导并用柯西不等式 + 单侧 Lipschitz
      -dW~/dt <= sqrt(E||f-g||^2) + L*W~,   L = max eig((A+A^T)/2)
  - 积分得 W2[p0,q0] <= ∫_0^T I_t sqrt(E||f-g||^2) dt + I_T W2[pT,qT]
  - 验证：线性漂移下 W2 有闭式，不等式成立且松紧可量化

参考：苏剑林《生成扩散模型漫谈（十六）：W距离 ≤ 得分匹配》
      https://spaces.ac.cn/archives/9467

运行：python ch10_wdist_score_matching.py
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

A = np.array([[-0.5, 0.0], [0.0, -0.2]])
L = np.max(np.linalg.eigvalsh((A + A.T) / 2))       # 单侧 Lipschitz 常数
EPS = 0.1
T = 2.0
H = 1e-3


def integrate(u):
    """积分 d' = A d + u(t)，d(0)=0；返回时间网格与 d、以及 W~=||d||。"""
    ts = np.arange(0, T + H / 2, H)
    d = np.zeros(2)
    ds = [d.copy()]
    for t in ts[:-1]:
        def rhs(t, d):
            return A @ d + u(t)
        k1 = rhs(t, d)
        k2 = rhs(t + H / 2, d + H / 2 * k1)
        k3 = rhs(t + H / 2, d + H / 2 * k2)
        k4 = rhs(t + H, d + H * k3)
        d = d + H * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        ds.append(d.copy())
    ds = np.array(ds)
    return ts, ds


def bound_curve(ts, u):
    """∫_0^t exp(∫_0^s L) * sqrt(E||f-g||^2) ds，在同一网格上做累积梯形积分。"""
    us = u(ts)
    integrand = np.exp(L * ts) * np.linalg.norm(us, axis=1)
    val = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(ts))])
    return val


def make_u(dirv, freq):
    """u(t)=EPS*cos(freq*t)*dirv，标量 t 返回 (2,)，数组 t 返回 (n,2)。"""
    def f(t):
        t = np.asarray(t, dtype=float)
        c = np.cos(freq * t)
        if t.ndim == 0:
            return EPS * c * dirv
        return EPS * c[:, None] * dirv[None, :]
    return f


def main():
    cases = {
        '常值扰动': make_u(np.array([1.0, 0.0]), 0.0),
        '慢振荡': make_u(np.array([1.0, -1.0]), 2.0),
        '快振荡': make_u(np.array([1.0, -1.0]), 12.0),
    }
    curves = {}
    for name, u in cases.items():
        ts, ds = integrate(u)
        wn = np.linalg.norm(ds, axis=1)
        bd = bound_curve(ts, u)
        curves[name] = (ts, wn, bd)
        print('%s：T=%.1f 时实测 W2=%.6f，上界=%.6f，比值 %.3f'
              % (name, T, wn[-1], bd[-1], bd[-1] / max(wn[-1], 1e-12)))

    # ---------- 逐点检验微分不等式 ----------
    ts, wn, bd = curves['常值扰动']
    dwn = np.gradient(wn, ts)
    rhs = EPS + L * wn
    print('逐点检验 -dW~/dt <= sqrt(E||f-g||^2)+L*W~：最大违反量 %.3e' % (dwn - rhs).max())

    # ---------- 松弛度随扰动频率的变化 ----------
    freqs = [0.5, 1, 2, 4, 8, 16, 32]
    ratios = []
    for w in freqs:
        u = make_u(np.array([1.0, -1.0]), w)
        ts2, ds2 = integrate(u)
        ratios.append(bound_curve(ts2, u)[-1] / max(np.linalg.norm(ds2[-1]), 1e-12))
    print('上界/实测 随频率：%s' % ', '.join('%.0f:%.2f' % (f, r) for f, r in zip(freqs, ratios)))

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in cases:
        ts, wn, bd = curves[name]
        axes[0].plot(ts, wn, label='实测 W2：' + name)
        axes[0].plot(ts, bd, '--', label='上界：' + name)
    axes[0].set_xlabel('t'); axes[0].set_ylabel('W2')
    axes[0].set_title('同一初值下，上界始终压住实测 W 距离')
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

    axes[1].plot(freqs, ratios, 'o-', color='tab:red')
    axes[1].set_xscale('log')
    axes[1].set_xlabel('扰动频率')
    axes[1].set_ylabel('上界 / 实测')
    axes[1].set_title('扰动来回抵消后，上界越来越松')
    axes[1].grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_10_wdist_score_matching.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
