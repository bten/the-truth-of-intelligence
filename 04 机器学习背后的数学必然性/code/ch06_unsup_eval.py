# -*- coding: utf-8 -*-
"""
无监督语义相似度评测：whitening 并非总有效
  情景 A：句向量 = 低秩主题 + 巨大的公共均值（各向异性）。
      - 直接用余弦，均值主导 → 排序几乎失效；
      - 白化到满维，会把 28 个纯噪声维度也放大 → 反而更差；
      - 白化 + 截断到真实秩 k，才真正恢复语义排序。
  情景 B：判别信息恰好落在方差最大的方向上（如已对齐任务的 SimBERT）。
      - 白化除以大方差，把有用信号压到与噪声同量级 → 效果下降。

参考：苏剑林《无监督语义相似度哪家强？我们做了个比较全面的评测》
      https://spaces.ac.cn/archives/8321

运行：python ch06_unsup_eval.py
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

rng = np.random.default_rng(8321)


def whiten(X, beta=1.0, gamma=1.0, k=None):
    """BERT-whitening：x~ = (x - beta*mu) U Lambda^{-gamma/2}，可截断到 k 维。"""
    k = X.shape[1] if k is None else k
    m = X.mean(0)
    C = (X - beta * m).T @ (X - beta * m) / len(X)
    U, S, _ = np.linalg.svd(C)
    return (X - beta * m) @ U[:, :k] * S[:k] ** (-gamma / 2)


def cos_pairs(Y, I, J):
    A, B = Y[I], Y[J]
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------- 情景 A：低秩主题 + 巨大的公共均值 ----------------
n, D, r = 200, 32, 4
z = rng.normal(size=(n, r))
M = rng.normal(size=(r, D)) * np.array([3.0, 1.0, 0.3, 0.1])[:, None]
u = rng.normal(size=D)
u = u - (u @ M.T) @ np.linalg.pinv(M @ M.T) @ M        # 与主题子空间正交
u /= np.linalg.norm(u)
XA = z @ M + 6.0 * u + 0.02 * rng.normal(size=(n, D))
I, J = rng.integers(0, n, 2000), rng.integers(0, n, 2000)
gt = cos_pairs(z, I, J)                                # 真实语义相似度

res_A = {}
for name, Y in [('原始', XA), ('满维白化', whiten(XA)),
                ('白化降维 k=4', whiten(XA, 1, 1, 4)),
                ('白化降维 k=8', whiten(XA, 1, 1, 8))]:
    res_A[name] = spearman(gt, cos_pairs(Y, I, J))

print('情景 A（低秩主题 + 公共均值）与真实语义的 Spearman：')
for k, v in res_A.items():
    print('  %-14s %.4f' % (k, v))

# ---------------- 情景 B：判别信息在最大方差方向上 ----------------
nc, D2 = 600, 32
c = rng.choice([-1, 1], nc)
XB = rng.normal(size=(nc, D2))
XB[:, 0] += 3.0 * c                                   # 信号维度方差最大
I2, J2 = rng.integers(0, nc, 3000), rng.integers(0, nc, 3000)
lab = (c[I2] == c[J2]).astype(int)


def acc_pairs(Y):
    s = cos_pairs(Y, I2, J2)
    return float(((s > np.median(s)).astype(int) == lab).mean())


acc_raw, acc_wh = acc_pairs(XB), acc_pairs(whiten(XB))
print('情景 B（信号在最大方差方向）：原始余弦准确率 = %.4f，白化后 = %.4f，下降 %.4f'
      % (acc_raw, acc_wh, acc_raw - acc_wh))
print('情景 A 中满维白化相对原始的变化 = %+.4f，白化降维 k=4 的变化 = %+.4f'
      % (res_A['满维白化'] - res_A['原始'], res_A['白化降维 k=4'] - res_A['原始']))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
names = list(res_A.keys())
vals = [res_A[k] for k in names]
bars = ax[0].bar(range(len(names)), vals,
                 color=['gray', 'tab:red', 'tab:green', 'tab:olive'])
ax[0].axhline(vals[0], color='k', ls=':')
ax[0].set_xticks(range(len(names)))
ax[0].set_xticklabels(names, rotation=12)
ax[0].set_ylabel('与真实语义的 Spearman 相关')
ax[0].set_title('情景 A：满维白化有害，白化+降维才有效')
for b, v in zip(bars, vals):
    ax[0].text(b.get_x() + b.get_width() / 2, v + 0.02, '%.3f' % v,
               ha='center', fontsize=9)
ax[0].set_ylim(0, 1.15)
ax[0].grid(alpha=0.3, axis='y')

ax[1].bar([0, 1], [acc_raw, acc_wh], color=['gray', 'tab:red'], width=0.55)
ax[1].set_xticks([0, 1])
ax[1].set_xticklabels(['原始余弦', '白化后'])
ax[1].set_ylim(0.4, 1.0)
ax[1].set_ylabel('句对判别准确率')
ax[1].set_title('情景 B：信号在最大方差方向，白化反而降效')
for x, v in zip([0, 1], [acc_raw, acc_wh]):
    ax[1].text(x, v + 0.01, '%.3f' % v, ha='center', fontsize=10)
ax[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_04_06_unsup_eval.png', dpi=130)
print('已保存 fig_04_06_unsup_eval.png')
