# -*- coding: utf-8 -*-
"""
概率视角下的线性模型：逻辑回归有解析解吗？
  最大似然下逻辑回归没有解析解，但若假设 p(x|1)、p(x|0) 是协方差相同的正态分布，则
      ln p(1|x)/p(0|x) = x Sigma^{-1}(mu1-mu0)^T + b
  对比逻辑回归的线性打分 x w^T + b，立刻得到
      w = (mu1 - mu0) Sigma^{-1}，
      b = (mu0 Sigma^{-1} mu0^T - mu1 Sigma^{-1} mu1^T)/2 + ln(p1/p0)。
  本脚本在二维情形核对两条决策边界是否重合，并在高维病态、小样本情形比较泛化。

参考：苏剑林《概率视角下的线性模型：逻辑回归有解析解吗？》
      https://spaces.ac.cn/archives/8578

运行：python ch08_logreg_analytic.py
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

rng = np.random.default_rng(8578)


def analytic(X, y):
    """类均值 + 共同协方差：直接写出 (w, b)。"""
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    p1 = y.mean()
    S = np.cov(X.T, bias=True) + 1e-6 * np.eye(X.shape[1])
    Si = np.linalg.inv(S)
    w = (m1 - m0) @ Si
    b = 0.5 * (m0 @ Si @ m0 - m1 @ Si @ m1) + np.log(p1 / (1 - p1))
    return w, b


def fit_gd(X, y, iters=3000, lr=0.05):
    """全批量梯度下降求最大似然解。"""
    Xa = np.c_[X, np.ones(len(X))]
    w = np.zeros(X.shape[1] + 1)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xa @ w))
        w -= lr * Xa.T @ (p - y) / len(y)
    return w[:-1], w[-1]


def acc(X, y, w, b):
    return float(((X @ w + b > 0).astype(int) == y).mean())


# ---------- 二维情形：两条边界是否重合 ----------
mu0, mu1 = np.array([-1.6, -1.0]), np.array([1.4, 1.2])
Sigma = np.array([[1.4, 0.7], [0.7, 1.1]])


def gen2(n):
    y = rng.integers(0, 2, n)
    X = rng.multivariate_normal(np.zeros(2), Sigma, n) + np.where(
        y[:, None] == 1, mu1, mu0)
    return X, y


Xtr, ytr = gen2(400)
Xte, yte = gen2(4000)
wa, ba = analytic(Xtr, ytr)
wg, bg = fit_gd(Xtr, ytr, lr=0.5)
print('二维：解析解 w = [%.4f, %.4f]，b = %.4f；梯度下降 w = [%.4f, %.4f]，b = %.4f'
      % (wa[0], wa[1], ba, wg[0], wg[1], bg))
print('二维：解析解测试准确率 = %.4f，梯度下降 = %.4f'
      % (acc(Xte, yte, wa, ba), acc(Xte, yte, wg, bg)))
print('二维：两解的方向余弦 = %.6f'
      % float(wa @ wg / (np.linalg.norm(wa) * np.linalg.norm(wg))))

# ---------- 高维病态小样本：解析解的泛化优势 ----------
d = 50
Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
Big = (Q * np.linspace(4.0, 0.02, d)) @ Q.T
v = np.array([2.0, 1.5, 1.0, 0.7, 0.5])
m0, m1 = np.zeros(d), np.zeros(d)
m0[:5], m1[:5] = -v, v


def gen_d(n):
    y = rng.integers(0, 2, n)
    X = rng.multivariate_normal(np.zeros(d), Big, n) + np.where(
        y[:, None] == 1, m1, m0)
    return X, y


Xd_te, yd_te = gen_d(3000)
ns = [50, 100, 400]
res = {}
for n in ns:
    a, g = [], []
    for _ in range(5):
        Xs, ys = gen_d(n)
        a.append(acc(Xd_te, yd_te, *analytic(Xs, ys)))
        g.append(acc(Xd_te, yd_te, *fit_gd(Xs, ys)))
    res[n] = (np.mean(a), np.mean(g))
    print('高维 d=50、训练样本 %3d：解析解 = %.4f，梯度下降 = %.4f'
          % (n, res[n][0], res[n][1]))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(Xtr[ytr == 0, 0], Xtr[ytr == 0, 1], s=10, alpha=0.5, label='类别 0')
ax[0].scatter(Xtr[ytr == 1, 0], Xtr[ytr == 1, 1], s=10, alpha=0.5, label='类别 1')
xs = np.linspace(-6, 6, 200)
ax[0].plot(xs, -(wa[0] * xs + ba) / wa[1], 'k-', lw=2, label='解析解边界')
ax[0].plot(xs, -(wg[0] * xs + bg) / wg[1], 'r--', lw=2, label='梯度下降边界')
ax[0].set_xlim(-6, 6)
ax[0].set_ylim(-6, 6)
ax[0].set_xlabel('特征 1')
ax[0].set_ylabel('特征 2')
ax[0].set_title('正态类条件假设给出的解析边界')
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].bar(np.arange(len(ns)) - 0.2, [res[n][0] for n in ns], width=0.4, label='解析解')
ax[1].bar(np.arange(len(ns)) + 0.2, [res[n][1] for n in ns], width=0.4, label='梯度下降')
ax[1].set_xticks(range(len(ns)))
ax[1].set_xticklabels(['%d 样本' % n for n in ns])
ax[1].set_ylim(0.6, 1.02)
ax[1].set_ylabel('测试准确率')
ax[1].set_title('高维病态、小样本：解析解更稳')
ax[1].legend()
ax[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_04_08_logreg_analytic.png', dpi=130)
print('已保存 fig_04_08_logreg_analytic.png')
