# -*- coding: utf-8 -*-
"""
Naive Bayes is all you need ?
  - 朴素贝叶斯把上下文概率拆成 log p(x_t|x_j) 的等权平均；
  - 加权平均 (sum_j a_tj log p(x_t|x_j)) 即单层 Attention；
  - 在二阶依赖数据上比较等权 NB 与注意力加权的困惑度。

参考：苏剑林《Naive Bayes is all you need ?》
      https://spaces.ac.cn/archives/9648

运行：python ch11_nb_all_you_need.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(1)
V, T = 5, 6                 # 词表大小与序列长度
a, b = 1.8, 1.0             # 真实模型的二阶 / 一阶依赖强度

# 真实条件分布 p(x_t | x_{t-1}, x_{t-2}) 正比于 exp(a*[同前一个] + b*[同前两个])
W = 0.15 * rng.normal(size=(V, V, V))
logits = np.zeros((V, V, V))
for i in range(V):
    for j in range(V):
        for x in range(V):
            logits[i, j, x] = a * (x == i) + b * (x == j) + W[i, j, x]
P = np.exp(logits - logits.max(axis=2, keepdims=True))
P /= P.sum(axis=2, keepdims=True)

# 从真实模型采样序列
M = 60000
seqs = np.zeros((M, T), dtype=int)
seqs[:, 0] = rng.integers(0, V, M)
for t in range(1, T):
    u = rng.random(M)
    cum = np.cumsum(P[seqs[:, t - 1], seqs[:, max(t - 2, 0)]], axis=1)
    seqs[:, t] = (u[:, None] > cum).sum(axis=1)
    seqs[:, t] = np.minimum(seqs[:, t], V - 1)

# 估计一元与成对条件分布（加 0.5 平滑）
uni = (np.bincount(seqs.ravel(), minlength=V) + 0.5) / (seqs.size + 0.5 * V)
pair = np.zeros((V, V))
for t in range(T - 1):
    for y in range(V):
        m = seqs[:, t] == y
        pair[y] = np.bincount(seqs[m, t + 1], minlength=V) + 0.5
pair /= pair.sum(axis=1, keepdims=True)
L = np.log(pair)                       # L[y, x] = log p(x_t = x | x_j = y)

ctx = seqs[:, :T - 1]
tgt = seqs[:, -1]
ctx_idx = ctx[:, 0]
for j in range(1, T - 1):
    ctx_idx = ctx_idx * V + ctx[:, j]
ctx_idx = ctx_idx.astype(np.int64)

# 等权朴素贝叶斯：sum_j log p(x|x_j) - (t-2) log p(x)
nb = np.zeros((M, V))
for j in range(T - 1):
    nb += L[ctx[:, j]]
nb -= (T - 2) * np.log(uni)
nb -= nb.max(axis=1, keepdims=True)
nb = np.exp(nb)
nb /= nb.sum(axis=1, keepdims=True)

# 注意力加权：query 为最后一个上下文 token，权重 softmax(beta*1[x_j=x_{T-1}])
beta = 3.0
att_w = np.exp(beta * (ctx == ctx[:, -1:]).astype(float))
att_w /= att_w.sum(axis=1, keepdims=True)
att = np.zeros((M, V))
for j in range(T - 1):
    att += att_w[:, j:j + 1] * L[ctx[:, j]]
att -= att.max(axis=1, keepdims=True)
att = np.exp(att)
att /= att.sum(axis=1, keepdims=True)

# 真实条件（只依赖最近两个 token）
true = P[ctx[:, -1], ctx[:, -2]]


def nll(q):
    """平均负对数似然，一维分布自动广播到每个样本。"""
    q = np.broadcast_to(q, (M, V)) if q.ndim == 1 else q
    return float(-np.mean(np.log(np.maximum(q[np.arange(M), tgt], 1e-12))))


nll_true, nll_nb, nll_att, nll_uni = nll(true), nll(nb), nll(att), nll(uni)
print("序列数 M=%d，词表 V=%d，上下文长度 %d" % (M, V, T - 1))
print("真实条件 NLL=%.6f  PPL=%.4f" % (nll_true, np.exp(nll_true)))
print("等权 NB     NLL=%.6f  PPL=%.4f" % (nll_nb, np.exp(nll_nb)))
print("注意力加权  NLL=%.6f  PPL=%.4f" % (nll_att, np.exp(nll_att)))
print("一元基线    NLL=%.6f  PPL=%.4f" % (nll_uni, np.exp(nll_uni)))
print("NB 相对真实模型的 KL ≈ %.6f" % (nll_nb - nll_true))
print("注意力相对真实模型的 KL ≈ %.6f" % (nll_att - nll_true))

# 数值核验：注意力加权 = (sum_j a_j * onehot(x_j)) 与 L 的内积
i0 = 0
feat = np.zeros(V)
for j in range(T - 1):
    feat[ctx[i0, j]] += att_w[i0, j]
diff = np.max(np.abs(feat @ L - (att_w[i0] @ L[ctx[i0]])))
print("单条上下文上两种注意力计算方式的最大偏差 = %.2e" % diff)

# 同一上下文下三种分布
k = int(np.argmax(true.sum(axis=1)))
true_k = P[ctx[k, -1], ctx[k, -2]]
print("\n示例上下文 %s 的目标分布：" % (ctx[k].tolist()))
print("  真实   :", np.round(true_k, 4))
print("  等权NB :", np.round(nb[k], 4))
print("  注意力 :", np.round(att[k], 4))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
xx = np.arange(V)
axes[0].bar(xx - 0.26, true_k, 0.26, label='真实', color='k')
axes[0].bar(xx, nb[k], 0.26, label='等权 NB', color='tab:blue')
axes[0].bar(xx + 0.26, att[k], 0.26, label='注意力加权', color='tab:orange')
axes[0].set_xlabel('目标 token')
axes[0].set_ylabel('概率')
axes[0].set_title('同一上下文下的预测分布')
axes[0].legend()
axes[0].grid(alpha=0.3)

names = ['真实', '注意力', '等权NB', '一元']
ppls = [np.exp(nll_true), np.exp(nll_att), np.exp(nll_nb), np.exp(nll_uni)]
axes[1].bar(names, ppls, color=['k', 'tab:orange', 'tab:blue', 'gray'])
for i, v in enumerate(ppls):
    axes[1].text(i, v + 0.02, "%.3f" % v, ha='center')
axes[1].set_ylabel('困惑度 PPL')
axes[1].set_title('不同建模方式的困惑度')
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_04_11_nb.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_04_11_nb.png")
