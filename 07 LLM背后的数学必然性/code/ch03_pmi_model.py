# -*- coding: utf-8 -*-
"""
从条件概率到互信息：为什么直接建模 PMI 更自然
（苏剑林《更别致的词向量模型(二)：对语言进行建模》 https://spaces.ac.cn/archives/4669）

脚本构造一份有方向的共现统计，比较
    P(w2|w1) = P(w1,w2)/P(w1)     与     PMI = log[P(w1,w2)/(P(w1)P(w2))]
的对称性、有界性，并验证朴素假设下互信息的可加性。

运行：python ch03_pmi_model.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

out_dir = os.path.dirname(os.path.abspath(__file__))
WORDS = ["电影院", "电影", "爆米花", "导演", "观众", "票房", "屏幕", "剧本"]
V = len(WORDS)

# 词频与"有方向"的亲和度：从电影院更容易想到电影，反过来则不然
p_word = np.array([0.12, 0.20, 0.08, 0.10, 0.15, 0.10, 0.12, 0.13])
p_word = p_word / p_word.sum()

A = np.zeros((V, V))
edge = {
    ("电影院", "电影"): 3.0, ("电影院", "爆米花"): 2.0, ("电影院", "屏幕"): 1.6,
    ("电影院", "观众"): 1.0, ("电影", "导演"): 2.2, ("电影", "观众"): 2.0,
    ("电影", "票房"): 1.4, ("电影", "剧本"): 1.0, ("爆米花", "电影院"): 2.6,
    ("爆米花", "观众"): 1.2, ("导演", "剧本"): 2.6, ("导演", "票房"): 1.2,
    ("观众", "电影院"): 1.6, ("观众", "电影"): 1.8, ("观众", "爆米花"): 0.9,
    ("票房", "电影"): 2.2, ("票房", "导演"): 1.0, ("屏幕", "电影院"): 2.2,
    ("屏幕", "电影"): 1.8, ("屏幕", "爆米花"): 1.0, ("剧本", "导演"): 2.4,
    ("剧本", "电影"): 1.4,
}
for (a, b), v in edge.items():
    A[WORDS.index(a), WORDS.index(b)] = v

# 对称化：窗口共现不区分左右，联合概率取两个方向之和
raw = np.outer(p_word, p_word) * (A + A.T)
Pij = raw / raw.sum()
Pij = (Pij + Pij.T) / 2
# 少量平滑，模拟真实语料中给零频词对的估值
eps = 0.01
Pij = (1 - eps) * Pij + eps / (V * V)
Pij = Pij / Pij.sum()
Pi = Pij.sum(axis=1)

cond = Pij / Pi[:, None]                 # P(w2|w1)，行和为 1
PMI = np.log(Pij / np.outer(Pi, Pi))

print("=== 对称性 ===")
print("条件概率最大不对称 |P(j|i)-P(i|j)| = %.6f"
      % np.max(np.abs(cond - cond.T)))
print("PMI 最大不对称 = %.3e" % np.max(np.abs(PMI - PMI.T)))
i, j = WORDS.index("电影院"), WORDS.index("电影")
print("P(电影|电影院) = %.4f，P(电影院|电影) = %.4f" % (cond[i, j], cond[j, i]))

print("\n=== 有界性 ===")
print("条件概率取值范围 = [%.4f, %.4f]，行和最大偏差 = %.3e"
      % (cond.min(), cond.max(), np.max(np.abs(cond.sum(axis=1) - 1))))
print("PMI 取值范围 = [%.4f, %.4f]" % (PMI.min(), PMI.max()))
print("互信息 I(X;Y) = sum p_ij PMI_ij = %.6f nats"
      % np.sum(Pij * PMI))

print("\n=== 朴素假设下 PMI 的可加性 ===")
# P(q1,q2,a) = P(q1)P(q2)P(a|q1)P(a|q2)/P(a)，验证 PMI(q1,q2;a)=PMI(q1;a)+PMI(q2;a)
res = 0.0
for q1 in range(V):
    for q2 in range(V):
        for a in range(V):
            pmi_comp = np.log(cond[q1, a] * cond[q2, a] / Pi[a] ** 2)
            pmi_sum = np.log(cond[q1, a] / Pi[a]) + np.log(cond[q2, a] / Pi[a])
            res = max(res, abs(pmi_comp - pmi_sum))
print("三元组最大分解误差 = %.3e" % res)
print("示例：PMI(电影院,爆米花;观众) = %.6f，两项之和 = %.6f"
      % (np.log(cond[i, 4] * cond[2, 4] / Pi[4] ** 2),
         np.log(cond[i, 4] / Pi[4]) + np.log(cond[2, 4] / Pi[4])))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

ax = axes[0]
im = ax.imshow(cond, cmap="Blues")
ax.set_xticks(range(V))
ax.set_yticks(range(V))
ax.set_xticklabels(WORDS, rotation=90, fontsize=8)
ax.set_yticklabels(WORDS, fontsize=8)
ax.set_title("条件概率 $P(w_2|w_1)$：不对称、有界")
ax.set_xlabel("$w_2$")
ax.set_ylabel("$w_1$")
fig.colorbar(im, ax=ax, fraction=0.046)

ax = axes[1]
im = ax.imshow(PMI, cmap="RdBu_r", vmin=-np.abs(PMI).max(), vmax=np.abs(PMI).max())
ax.set_xticks(range(V))
ax.set_yticks(range(V))
ax.set_xticklabels(WORDS, rotation=90, fontsize=8)
ax.set_yticklabels(WORDS, fontsize=8)
ax.set_title("PMI：对称、无界")
ax.set_xlabel("$w_2$")
ax.set_ylabel("$w_1$")
fig.colorbar(im, ax=ax, fraction=0.046)

ax = axes[2]
xs = cond.ravel()
ys = cond.T.ravel()
ax.scatter(xs, ys, s=26, color="#4C72B0", alpha=0.8, label="词对")
lim = [0, max(xs.max(), ys.max()) * 1.05]
ax.plot(lim, lim, "--", color="#C44E52", lw=1.3, label="$y=x$")
ax.set_xlabel("$P(w_2|w_1)$")
ax.set_ylabel("$P(w_1|w_2)$")
ax.set_title("条件概率偏离对角线")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_pmi_model.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_pmi_model.png")
