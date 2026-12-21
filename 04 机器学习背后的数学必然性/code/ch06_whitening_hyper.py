# -*- coding: utf-8 -*-
"""
BERT-whitening 的两个超参数：均值压缩 beta 与方差压缩 gamma
  x~ = (x - beta*mu) U Lambda^{-gamma/2}
  - beta=gamma=1 是原始白化；beta=gamma=0 只剩正交变换 U，余弦不变；
  - 检验余弦分布、协方差各维方差、以及降维到 k 维后的偏差。

参考：苏剑林《当BERT-whitening引入超参数：总有一款适合你》
      https://spaces.ac.cn/archives/9079

运行：python ch06_whitening_hyper.py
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

rng = np.random.default_rng(9079)
N, D = 400, 64

# 构造各向异性的“句向量”：非零均值 + 幂律衰减的奇异值谱（模拟 BERT 输出）
mu = 3.0 * np.sqrt(D) * rng.normal(size=D) / np.linalg.norm(rng.normal(size=D))
spec = np.linspace(3.0, 0.15, D)                    # 主方向方差大，尾部方差小
Q = np.linalg.qr(rng.normal(size=(D, D)))[0]        # 随机正交基
X = mu + rng.normal(size=(N, D)) * spec
X = X @ Q


def whiten(X, beta, gamma, k=None):
    """带超参的白化变换，返回变换后的句向量（行向量）。"""
    k = X.shape[1] if k is None else k
    m = X.mean(0)
    C = (X - beta * m).T @ (X - beta * m) / len(X)   # 协方差
    U, S, _ = np.linalg.svd(C)                       # S 已从大到小排列
    return (X - beta * m) @ U[:, :k] * S[:k] ** (-gamma / 2)


def cos_pairs(Y, I, J):
    A, B = Y[I], Y[J]
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))


I = rng.integers(0, N, 5000)
J = rng.integers(0, N, 5000)
c0 = cos_pairs(X, I, J)                       # 原始余弦
c11 = cos_pairs(whiten(X, 1, 1), I, J)        # 白化（beta=gamma=1）
c00 = cos_pairs(whiten(X, 0, 0), I, J)        # 只做正交变换
c11k = cos_pairs(whiten(X, 1, 1, 16), I, J)   # 白化后降到 16 维
c00k = cos_pairs(whiten(X, 0, 0, 16), I, J)   # 只旋转后降到 16 维

var_before = np.linalg.svd((X - X.mean(0)).T @ (X - X.mean(0)) / N, compute_uv=False)
var_after = np.var(whiten(X, 1, 1), axis=0)

print('主成分方差极差 变换前 = %.4f，白化后各维方差极差 = %.6f'
      % (var_before.max() / var_before.min(), var_after.max() / var_after.min()))
print('beta=gamma=0 与原始余弦的最大偏差 = %.3e' % np.abs(c00 - c0).max())
print('余弦均值  原始 = %.4f，白化 = %.4f，降到16维(白化) = %.4f'
      % (c0.mean(), c11.mean(), c11k.mean()))
print('余弦标准差 原始 = %.4f，白化 = %.4f' % (c0.std(), c11.std()))
print('降到16维相对满维白化的平均偏差：beta=gamma=1 为 %.4f，beta=gamma=0 为 %.4f'
      % (np.abs(c11k - c11).mean(), np.abs(c00k - c00).mean()))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

ax[0].hist(c0, bins=60, alpha=0.55, label='原始句向量')
ax[0].hist(c11, bins=60, alpha=0.55, label=r'白化 $\beta=\gamma=1$')
ax[0].hist(c00, bins=60, alpha=0.55, label=r'仅旋转 $\beta=\gamma=0$')
ax[0].set_xlabel('随机句对余弦相似度')
ax[0].set_ylabel('样本数')
ax[0].set_title('两个超参如何改变相似度分布')
ax[0].legend()
ax[0].grid(alpha=0.3)

eig = np.linalg.svd((X - X.mean(0)).T @ (X - X.mean(0)) / N, compute_uv=False)
ax[1].plot(np.arange(1, D + 1), np.log10(eig), marker='o', ms=3, label=r'$\Sigma$ 的奇异值')
ax[1].axvline(16, color='red', ls='--', label='降维截断 k=16')
ax[1].set_xlabel('主成分序号')
ax[1].set_ylabel(r'$\log_{10}$ 方差')
ax[1].set_title('方差谱与降维截断点')
ax[1].legend()
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_06_whitening.png', dpi=130)
print('已保存 fig_04_06_whitening.png')
