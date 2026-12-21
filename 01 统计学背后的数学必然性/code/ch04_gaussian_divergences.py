# -*- coding: utf-8 -*-
"""
两个多元正态分布的 KL 散度、巴氏距离和 W 距离（2-Wasserstein）

  KL(p||q) = 1/2 [ (mu_p-mu_q)^T Sq^{-1} (mu_p-mu_q)
                   - log det(Sq^{-1} Sp) + tr(Sq^{-1} Sp) - n ]

  BD(p,q)  = 1/2 log( det(S) / sqrt(det(Sp) det(Sq)) )
             + 1/8 (mu_p-mu_q)^T S^{-1} (mu_p-mu_q),  S = (Sp+Sq)/2

  W2^2     = ||mu_p-mu_q||^2 + tr(Sp) + tr(Sq)
             - 2 tr( (Sp^{1/2} Sq Sp^{1/2})^{1/2} )

  脚本用二维网格积分核对 KL 与 BD，用 Brenier 最优映射的蒙特卡洛核对 W2，
  并验证 W2 的两个流传版本（Schur 补版与 Fréchet 版）数值等价。

参考：苏剑林《两个多元正态分布的KL散度、巴氏距离和W距离》
      https://spaces.ac.cn/archives/8512

运行：python ch04_gaussian_divergences.py
"""

import numpy as np
from scipy.linalg import sqrtm
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(8512)
trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz  # numpy>=2.0 更名，这里做兼容


def spd_sqrt(S):
    """正定对称矩阵的平方根。"""
    w, V = np.linalg.eigh((S + S.T) / 2.0)
    w = np.clip(w, 0.0, None)
    return (V * np.sqrt(w)) @ V.T


def kl_gauss(mp, Sp, mq, Sq):
    n = mp.size
    d = mp - mq
    Sq_inv = np.linalg.inv(Sq)
    return 0.5 * (d @ Sq_inv @ d
                  - np.linalg.slogdet(Sq_inv @ Sp)[1]
                  + np.trace(Sq_inv @ Sp) - n)


def bhattacharyya(mp, Sp, mq, Sq):
    S = 0.5 * (Sp + Sq)
    d = mp - mq
    logdet_term = 0.5 * np.log(np.linalg.det(S)
                               / np.sqrt(np.linalg.det(Sp) * np.linalg.det(Sq)))
    return logdet_term + 0.125 * d @ np.linalg.inv(S) @ d


def w2_schur(mp, Sp, mq, Sq):
    """版本 1：tr((Sp^{1/2} Sq Sp^{1/2})^{1/2})。"""
    d = mp - mq
    A = spd_sqrt(Sp)
    cross = np.trace(spd_sqrt(A @ Sq @ A))
    return d @ d + np.trace(Sp) + np.trace(Sq) - 2.0 * cross


def w2_frechet(mp, Sp, mq, Sq):
    """版本 2（Fréchet / FID）：tr((Sp Sq)^{1/2})。"""
    d = mp - mq
    cross = np.real(np.trace(sqrtm(Sp @ Sq)))
    return d @ d + np.trace(Sp) + np.trace(Sq) - 2.0 * cross


def w2_brenier_mc(mp, Sp, mq, Sq, N=400000):
    """
    独立核对：高斯之间的最优映射为
        T(x) = mu_q + A B^{-1} A (x - mu_p),  A = Sq^{1/2}, B = (A Sp A)^{1/2},
    且 W2^2 = E ||x - T(x)||^2，于是可用蒙特卡洛估计。
    """
    A = spd_sqrt(Sq)
    B = spd_sqrt(A @ Sp @ A)
    M = A @ np.linalg.inv(B) @ A
    X = rng.multivariate_normal(mp, Sp, size=N)
    T = mq + (X - mp) @ M.T
    return float(np.mean(np.sum((X - T) ** 2, axis=1)))


def gauss_pdf(mu, S, X, Y):
    d = np.stack([X - mu[0], Y - mu[1]], axis=-1)
    quad = np.einsum('...i,ij,...j->...', d, np.linalg.inv(S), d)
    return np.exp(-0.5 * quad) / np.sqrt((2 * np.pi) ** 2 * np.linalg.det(S))


def kl_grid(mp, Sp, mq, Sq, R=7.0, M=801):
    """二维网格数值积分 ∫ p log(p/q)。"""
    x = np.linspace(-R, R, M)
    X, Y = np.meshgrid(x, x)
    p = gauss_pdf(mp, Sp, X, Y)
    q = gauss_pdf(mq, Sq, X, Y)
    with np.errstate(divide='ignore', invalid='ignore'):
        f = np.where(p > 1e-300, p * np.log(p / q), 0.0)
    return float(trapz(trapz(f, x, axis=0), x))


def bd_grid(mp, Sp, mq, Sq, R=7.0, M=801):
    """巴氏距离 = -log ∫ sqrt(p q)，数值积分核对。"""
    x = np.linspace(-R, R, M)
    X, Y = np.meshgrid(x, x)
    p = gauss_pdf(mp, Sp, X, Y)
    q = gauss_pdf(mq, Sq, X, Y)
    overlap = trapz(trapz(np.sqrt(p * q), x, axis=0), x)
    return float(-np.log(overlap))


mp = np.array([0.4, -0.3])
mq = np.array([-0.6, 0.5])
Sp = np.array([[1.0, 0.30], [0.30, 0.80]])
Sq = np.array([[0.70, -0.25], [-0.25, 1.30]])

print("均值差 =", np.round(mp - mq, 3))
print("\n度量        解析式        数值积分/蒙特卡洛     偏差")
print("KL        %10.6f   %10.6f   %+.2e"
      % (kl_gauss(mp, Sp, mq, Sq), kl_grid(mp, Sp, mq, Sq),
         kl_gauss(mp, Sp, mq, Sq) - kl_grid(mp, Sp, mq, Sq)))
print("BD        %10.6f   %10.6f   %+.2e"
      % (bhattacharyya(mp, Sp, mq, Sq), bd_grid(mp, Sp, mq, Sq),
         bhattacharyya(mp, Sp, mq, Sq) - bd_grid(mp, Sp, mq, Sq)))
w2_formula = w2_schur(mp, Sp, mq, Sq)
w2_mc = w2_brenier_mc(mp, Sp, mq, Sq)
print("W2^2      %10.6f   %10.6f   %+.2e"
      % (w2_formula, w2_mc, w2_formula - w2_mc))

print("\nW2 两个版本的数值一致性：")
print("  Schur 补版  tr((Sp^{1/2} Sq Sp^{1/2})^{1/2}) = %.10f" % w2_schur(mp, Sp, mq, Sq))
print("  Fréchet 版  tr((Sp Sq)^{1/2})                 = %.10f" % w2_frechet(mp, Sp, mq, Sq))
print("  差 = %.2e" % abs(w2_schur(mp, Sp, mq, Sq) - w2_frechet(mp, Sp, mq, Sq)))

# 对角情形：W2^2 必须退化为 ||mu_p-mu_q||^2 + sum_i (sigma_p,i - sigma_q,i)^2
a = np.array([2.0, 0.5])
b = np.array([0.8, 1.5])
Spd = np.diag(a)
Sqd = np.diag(b)
exact = (mp - mq) @ (mp - mq) + np.sum((np.sqrt(a) - np.sqrt(b)) ** 2)
print("\n对角协方差：W2^2 公式 %.10f，逐分量闭式 %.10f，差 %.2e"
      % (w2_schur(mp, Spd, mq, Sqd), exact, abs(w2_schur(mp, Spd, mq, Sqd) - exact)))

# 对称性检查：W2(p,q) 与 W2(q,p)
print("W2^2 对称性：W2(p,q)=%.10f，W2(q,p)=%.10f"
      % (w2_schur(mp, Sp, mq, Sq), w2_schur(mq, Sq, mp, Sp)))

# 随机正定矩阵上比较两个 W2 版本
max_diff = 0.0
for _ in range(30):
    A1 = rng.normal(size=(2, 2))
    A2 = rng.normal(size=(2, 2))
    S1 = A1 @ A1.T / 2.0 + 0.4 * np.eye(2)
    S2 = A2 @ A2.T / 2.0 + 0.4 * np.eye(2)
    max_diff = max(max_diff,
                   abs(w2_schur(mp, S1, mq, S2) - w2_frechet(mp, S1, mq, S2)))
print("30 组随机正定协方差上两版本最大差 = %.2e" % max_diff)

# 图 1：距离随均值分离的变化
ts = np.linspace(0, 4, 200)
kls, bds, w2s = [], [], []
for t in ts:
    d = np.array([t, -0.5 * t])
    mp_t = 0.5 * d
    mq_t = -0.5 * d
    kls.append(kl_gauss(mp_t, Sp, mq_t, Sq))
    bds.append(bhattacharyya(mp_t, Sp, mq_t, Sq))
    w2s.append(w2_schur(mp_t, Sp, mq_t, Sq))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].plot(ts, kls, lw=2, label='KL 散度')
axes[0].plot(ts, bds, lw=2, label='巴氏距离 BD')
axes[0].plot(ts, w2s, lw=2, label='$W_2^2$')
axes[0].set_xlabel('均值分离尺度 $t$（$\\mu_p-\\mu_q = t[1,-0.5]$）')
axes[0].set_ylabel('度量值')
axes[0].set_title('三种度量都随均值分离单调增长（方差不匹配时 KL/BD 有常数底）')
axes[0].legend()
axes[0].grid(alpha=0.3)

mc_vals, form_vals = [], []
for _ in range(20):
    A1 = rng.normal(size=(2, 2))
    A2 = rng.normal(size=(2, 2))
    S1 = A1 @ A1.T / 2.0 + 0.4 * np.eye(2)
    S2 = A2 @ A2.T / 2.0 + 0.4 * np.eye(2)
    m1 = rng.normal(size=2)
    m2 = rng.normal(size=2)
    mc_vals.append(w2_brenier_mc(m1, S1, m2, S2, N=200000))
    form_vals.append(w2_schur(m1, S1, m2, S2))
mc_vals = np.array(mc_vals)
form_vals = np.array(form_vals)
lim = [0, max(mc_vals.max(), form_vals.max()) * 1.1]
axes[1].plot(lim, lim, 'k--', lw=1, label='$y=x$')
axes[1].scatter(form_vals, mc_vals, s=28, zorder=3, label='随机高斯对')
axes[1].set_xlim(lim)
axes[1].set_ylim(lim)
axes[1].set_xlabel('解析式 $W_2^2$')
axes[1].set_ylabel('Brenier 映射蒙特卡洛')
axes[1].set_title('W2 解析式与最优传输蒙特卡洛核对')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_04_gaussian_divergence.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_01_04_gaussian_divergence.png")
