# -*- coding: utf-8 -*-
"""
CoSENT（二）：特征式匹配与交互式匹配到底差多少
  1) 特征式只在固定句向量上算 cos，交互式允许把两个句子放到一起做深层比较；
  2) 理论极限：JL 引理说明 n 个样本的两两内积可压到 O(log n) 维，
     即“特征式原则上能拟合交互式”，真正的差距来自连续性 vs 对抗性；
  3) 数值实验：高字面重叠、语义反转的负样本上，特征式的判别边界被重叠度淹没。

参考：苏剑林《CoSENT（二）：特征式匹配与交互式匹配有多大差距？》
      https://spaces.ac.cn/archives/8860

运行：python ch06_cosent_gap.py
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

rng = np.random.default_rng(8860)

# ---------- 第一部分：字面重叠 + 语义反转 ----------
n_pair, D, alpha, sigma = 300, 8, 4.0, 0.35
topic = rng.normal(size=(n_pair // 2, D))
topic /= np.linalg.norm(topic, axis=1, keepdims=True)
neg = rng.integers(0, 2, n_pair // 2).astype(float)


def make_sentence(t, nf):
    """句向量 = alpha*主题方向 + 扰动词 + 是否含否定的标记维度。"""
    return np.c_[alpha * t + sigma * rng.normal(size=(len(t), D)), nf]


A = make_sentence(topic, neg)                        # 同义句对（否定一致）
B = make_sentence(topic, neg)
B_hard = make_sentence(topic, 1 - neg)               # 对抗负例（否定相反）


def cos(u, v):
    return (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))


pos_score, neg_score = cos(A, B), cos(A, B_hard)
feat = np.r_[pos_score, neg_score]
inter = np.r_[pos_score - 2.0 * np.abs(A[:, -1] - B[:, -1]),
              neg_score - 2.0 * np.abs(A[:, -1] - B_hard[:, -1])]
labels = np.r_[np.ones(len(A)), np.zeros(len(A))]


def accuracy(scores, noise=0.0):
    s = scores + rng.normal(scale=noise, size=scores.shape)
    return ((s > np.median(s)).astype(int) == labels).mean()


print('正例余弦均值 = %.4f，对抗负例余弦均值 = %.4f，间距 = %.4f'
      % (pos_score.mean(), neg_score.mean(), pos_score.mean() - neg_score.mean()))
print('特征式（cos）准确率 = %.4f；加入否定位对比的交互式准确率 = %.4f'
      % (accuracy(feat), accuracy(inter)))

noises = np.linspace(0, 0.25, 12)
acc_f = [accuracy(feat, s) for s in noises]
acc_i = [accuracy(inter, s) for s in noises]
print('噪声 0.25 时：特征式 = %.4f，交互式 = %.4f' % (acc_f[-1], acc_i[-1]))

# ---------- 第二部分：相似度矩阵的低秩结构，维数只要 O(log n) ----------
n, d, r = 200, 200, 10
C = rng.normal(size=(n, r)) * np.linspace(1.0, 0.3, r)   # 潜在概念载荷
W = rng.normal(size=(r, d)) / np.sqrt(r)
X = C @ W + 0.01 * rng.normal(size=(n, d))              # 句向量落在 r 维子空间附近
S = X @ X.T
iu = np.triu_indices(n, 1)
base = S[iu]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


lam, U = np.linalg.eigh(S)
order = np.argsort(lam)[::-1]
lam, U = lam[order].clip(0), U[:, order]
rel_err = np.sqrt(np.r_[np.cumsum((lam ** 2)[::-1])[::-1][1:], 0.0] / np.sum(lam ** 2))
ks = [1, 2, 4, 6, 8, 10, 16, 32, 42]
sp = [spearman(base, ((U[:, :k] * lam[:k]) @ U[:, :k].T)[iu]) for k in ks]
err = [rel_err[k - 1] for k in ks]

k_jl = int(round(8 * np.log(n)))
print('相似度矩阵的有效秩（能量 99.9%%）= %d' % (np.searchsorted(np.cumsum(lam) / lam.sum(), 0.999) + 1))
print('n=200 时 8*ln(n) = %.1f；k=%d 处误差 = %.3e，Spearman = %.6f'
      % (8 * np.log(n), r, err[ks.index(10)], sp[ks.index(10)]))
print('k=8 处误差 = %.4f；对 10^6 个样本 8*ln(n) ≈ %.0f 维，仍在 BERT 的 768 维之内'
      % (err[ks.index(8)], 8 * np.log(1e6)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(noises, acc_f, 'o-', label='特征式（句向量 cos）')
ax[0].plot(noises, acc_i, 's-', label='交互式（含否定位对比）')
ax[0].set_xlabel('句向量噪声标准差')
ax[0].set_ylabel('句对判别准确率')
ax[0].set_title('字面重叠淹没语义反转')
ax[0].set_ylim(0.4, 1.02)
ax[0].legend()
ax[0].grid(alpha=0.3)

ax2 = ax[1]
ax2.plot(ks, sp, 'o-', color='tab:blue', label='相似度排序 Spearman')
ax2.set_xscale('log')
ax2.set_xlabel('保留维数 k')
ax2.set_ylabel('Spearman 相关', color='tab:blue')
ax2.axvline(r, color='red', ls='--', label='有效秩 r=%d' % r)
ax2.axvline(k_jl, color='green', ls='-.', label=r'$8\ln n \approx$ %d 维' % k_jl)
ax2b = ax2.twinx()
ax2b.plot(ks, err, 's--', color='tab:orange', label='相似度矩阵相对误差')
ax2b.set_yscale('log')
ax2b.yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))
ax2b.set_ylabel('相对误差（对数）', color='tab:orange')
ax2.set_title('低秩结构 + JL：维数只需 O(log n)')
ax2.legend(loc='lower right')
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_06_cosent_gap.png', dpi=130)
print('已保存 fig_04_06_cosent_gap.png')
