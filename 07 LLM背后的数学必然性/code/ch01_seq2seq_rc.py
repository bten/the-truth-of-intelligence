# -*- coding: utf-8 -*-
"""
seq2seq 阅读理解：答案作为条件概率链与多篇章概率平均
（苏剑林《万能的seq2seq：基于seq2seq的阅读理解问答》 https://spaces.ac.cn/archives/7115）

把篇章 P 与问题 Q 拼成一个输入 x=[P;Q]，答案 y=(y_1..y_m) 由自回归模型给出
    p(y|x) = Π_{t=1}^m p(y_t|x,y_<t)。
搜索场景下同一问题有多篇文章 x_1..x_M，文章的做法是在每一步把各篇章的
下一词分布取算术平均
    \bar p(y_t|·) = (1/M) Σ_m p_m(y_t|·)，
再在这个逐步平均分布上做 beam search。

本脚本量化三件事：
1) 链式分解的严格相等（残差为 0）；
2) "逐步平均后再连乘" 与 "序列概率直接平均" 不是同一个分布——前者是
   边缘分布的乘积，后者是混合分布，TV 距离与熵都不相同；
3) 候选空间与长度归一化：答案字符串只占 |V|^m 的极小一部分，而 beam
   排序必须引入长度惩罚，惩罚指数存在唯一的翻转点。

运行：python ch01_seq2seq_rc.py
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

rng = np.random.default_rng(7115)
out_dir = os.path.dirname(os.path.abspath(__file__))


def entropy(q):
    q = q[q > 0]
    return -np.sum(q * np.log(q))


# ----------------------------------------------------------------------
# 1. 链式分解严格相等
# ----------------------------------------------------------------------
joint = rng.random((3, 3))
joint /= joint.sum()
p_y1 = joint.sum(axis=1)
p_y2_given_y1 = joint / p_y1[:, None]
recon = p_y1[:, None] * p_y2_given_y1
print("=== 链式分解 ===")
print("p(y1)p(y2|y1) 与联合表的最大偏差：%.3e" % np.max(np.abs(recon - joint)))
print("联合表总和：%.12f" % joint.sum())

# ----------------------------------------------------------------------
# 2. 多篇章：逐步平均 vs 序列平均
# ----------------------------------------------------------------------
p1 = np.array([0.9, 0.1])
p2 = np.array([0.1, 0.9])
seq1 = np.outer(p1, p1).ravel()
seq2 = np.outer(p2, p2).ravel()
mix_seq = 0.5 * (seq1 + seq2)          # 先算序列概率，再对篇章平均
marg = 0.5 * (p1 + p2)                 # 先对每一步的分布平均
prod_marg = np.outer(marg, marg).ravel()  # 再当作独立逐步连乘

tv = 0.5 * np.abs(mix_seq - prod_marg).sum()
h_mean = entropy(seq1)                 # 单篇内部的平均熵（两篇相同）
h_mix = entropy(mix_seq)
h_prod = entropy(prod_marg)

print("\n=== 多篇章概率平均 ===")
print("逐步平均后再连乘的分布 (AA,AB,BA,BB)：%s"
      % " / ".join("%.4f" % v for v in prod_marg))
print("序列概率直接平均的分布 (AA,AB,BA,BB)：%s"
      % " / ".join("%.4f" % v for v in mix_seq))
print("两者 TV 距离：%.6f" % tv)
print("熵：单篇平均 %.6f，序列混合 %.6f，边缘乘积 %.6f" % (h_mean, h_mix, h_prod))

# ----------------------------------------------------------------------
# 3. 候选空间与长度归一化
# ----------------------------------------------------------------------
L_passage = 32
vocab = 21128
m_len = 4
n_spans = L_passage * (L_passage + 1) // 2
n_seqs = vocab ** m_len
print("\n=== 候选空间（L=32, |V|=21128, m=4） ===")
print("篇章内合法跨度数：%d" % n_spans)
print("词表序列空间 |V|^m：%.6e" % n_seqs)
print("子串占序列空间的比例：%.3e" % (n_spans / n_seqs))

logp_a, len_a = -4.0, 4
logp_b, len_b = -2.4, 2
# 解 logp_a/len_a^alpha = logp_b/len_b^alpha
alpha_star = np.log(logp_a / logp_b) / np.log(len_a / len_b)
print("\n=== 长度归一化 ===")
print("候选 A：logp=%.1f, len=%d；候选 B：logp=%.1f, len=%d" % (logp_a, len_a, logp_b, len_b))
print("原始 logp：B 胜（%.1f > %.1f）" % (logp_b, logp_a))
print("平均 logp：A 胜（%.4f > %.4f）" % (logp_a / len_a, logp_b / len_b))
print("排序翻转的临界指数 alpha* = %.6f" % alpha_star)

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
xpos = np.arange(4)
labels = ["AA", "AB", "BA", "BB"]
ax.bar(xpos - 0.2, mix_seq, width=0.4, color="#2b6cb0", label="序列概率平均")
ax.bar(xpos + 0.2, prod_marg, width=0.4, color="#c53030", label="逐步平均再连乘")
ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_ylabel("概率")
ax.set_title("两种平均不是同一个分布（TV=%.3f）" % tv)
ax.legend(fontsize=8)
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
ax.bar([0, 1, 2], [h_mean, h_mix, h_prod],
       color=["#2f855a", "#2b6cb0", "#c53030"], width=0.55)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["单篇平均", "序列混合", "边缘乘积"])
ax.set_ylabel("熵 (nats)")
ax.set_title("平均只会增加不确定性")
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
alphas = np.linspace(0.0, 1.5, 200)
score_a = logp_a / len_a ** alphas
score_b = logp_b / len_b ** alphas
ax.plot(alphas, score_a, color="#2b6cb0", lw=2, label="A: len=4")
ax.plot(alphas, score_b, color="#c53030", lw=2, label="B: len=2")
ax.axvline(alpha_star, color="#2f855a", ls="--", lw=1.2, label="$\\alpha^*$=%.3f" % alpha_star)
ax.axhline(-1.0, color="gray", ls=":", lw=1)
ax.set_xlabel("长度惩罚指数 $\\alpha$")
ax.set_ylabel("beam 得分 $\\log p / len^\\alpha$")
ax.set_title("长度归一化在 $\\alpha^*$ 处翻转排序")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_01_seq2seq_rc.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_01_seq2seq_rc.png")
