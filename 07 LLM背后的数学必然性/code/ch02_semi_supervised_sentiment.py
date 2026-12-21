# -*- coding: utf-8 -*-
"""
半监督情感分析：先用语言模型把 encoder 预训练好，再只学一个 d+1 参数的
线性头；自训练（伪标签）把 73.04% 抬到 73.48%。
（苏剑林《记录一次半监督的情感分析》 https://spaces.ac.cn/archives/4374）

脚本核验：
1. 参数账本：5.41M 里只有 1 万个参数属于"需要标签"的情感头（0.19%）；
2. 语言模型把 10000 类的均匀困惑度压到 81，压缩 123 倍；
3. 自训练的 73.04 -> 73.33 -> 73.47 -> 73.48 是几何收敛，
   每一步只能翻转决策边界附近的样本；
4. 0.44 个百分点的提升 = 216 个样本，落在 49000 样本的二项噪声边缘。

运行：python ch02_semi_supervised_sentiment.py
"""

import os
import math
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

V, DE, DH = 10000, 100, 1000     # 词表、词向量维、LSTM 隐层
N_TRAIN, N_TEST = 1000, 49000

# ----------------------------------------------------------------------
# 1. 参数账本
# ----------------------------------------------------------------------
p_emb = V * DE
p_lstm = 4 * ((DE + DH) * DH + DH)      # 三个门 + 候选，各 (in+hidden)*hidden
p_head = DH * 10 + 10 + 10 * 1 + 1      # 1000->10->1
p_total = p_emb + p_lstm + p_head
print("=== 参数账本：谁需要标签？ ===")
print("Embedding %d x %d          = %9d" % (V, DE, p_emb))
print("LSTM(%d->%d)               = %9d" % (DE, DH, p_lstm))
print("情感头 1000->10->1          = %9d" % p_head)
print("合计                        = %9d" % p_total)
print("情感头占比 = %.3f%%，训练样本/头参数 = %.4f"
      % (100.0 * p_head / p_total, N_TRAIN / p_head))

# ----------------------------------------------------------------------
# 2. 语言模型：困惑度
# ----------------------------------------------------------------------
lm_loss = [5.0376, 4.5587, 4.3968]
print("\n=== 预训练语言模型：把 10000 类压到 81 个有效候选 ===")
for i, l in enumerate(lm_loss, 1):
    print("epoch %d：loss %.4f nats，perplexity %.1f" % (i, l, math.exp(l)))
print("均匀分布 perplexity = %d；末轮压缩 %.1f 倍"
      % (V, V / math.exp(lm_loss[-1])))
print("每词净信息增益 = %.4f nats = %.4f bits"
      % (math.log(V) - lm_loss[-1], (math.log(V) - lm_loss[-1]) / math.log(2)))

# ----------------------------------------------------------------------
# 3. 自训练：几何收敛
# ----------------------------------------------------------------------
acc = np.array([73.04, 73.33, 73.47, 73.48])
print("\n=== 自训练：伪标签迭代 ===")
for i, a in enumerate(acc):
    print("第 %d 轮：%.2f%%%s" % (i, a, "（初始）" if i == 0 else ""))
gap = acc[-1] - acc
print("与终值的差距（百分点）：%s" % np.round(gap, 4))
ratios = gap[1:-1] / gap[:-2]
print("衰减比：%s，首轮比值 %.3f" % (np.round(ratios, 4), ratios[0]))
print("伪标签错误率 = 1 - %.2f%% = %.2f%%" % (acc[0], 100 - acc[0]))

# ----------------------------------------------------------------------
# 4. 提升的统计显著性
# ----------------------------------------------------------------------
d_pp = acc[-1] - acc[0]
changed = d_pp / 100 * N_TEST
p0 = acc[0] / 100
se = math.sqrt(2 * p0 * (1 - p0) / N_TEST) * 100
n_need = 2 * 1.96 ** 2 * p0 * (1 - p0) / (d_pp / 100) ** 2
print("\n=== 0.44 个百分点到底有多大 ===")
print("提升 %.2f 个百分点 = %.1f 个测试样本（共 %d）"
      % (d_pp, changed, N_TEST))
print("两次独立评估的二项标准误 ≈ %.3f 个百分点，差距约 %.2f sigma"
      % (se, d_pp / se))
print("要在 95%% 置信下分辨这个差距，每组约需 %.0f 个样本" % n_need)

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

ax = axes[0]
parts = [p_emb, p_lstm, p_head]
names = ["Embedding", "LSTM", "情感头"]
cols = ["#2b6cb0", "#38a169", "#c53030"]
ax.bar(range(3), [math.log10(p) for p in parts], color=cols)
for i, p in enumerate(parts):
    ax.text(i, math.log10(p) + 0.08, "%.2fM" % (p / 1e6), ha="center", fontsize=9)
ax.set_xticks(range(3))
ax.set_xticklabels(names)
ax.set_ylabel("$\\log_{10}$ 参数量")
ax.set_title("5.41M 参数中只有 1 万需要标签")
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
ep = [1, 2, 3]
ax.plot(ep, lm_loss, "o-", color="#2b6cb0", label="交叉熵 (nats)")
ax.axhline(math.log(V), ls="--", color="#a0aec0", lw=1)
ax.text(1.0, math.log(V) - 0.25, "均匀分布 $\\log 10000$", fontsize=8, color="#4a5568")
for x, l in zip(ep, lm_loss):
    ax.annotate("ppl=%.1f" % math.exp(l), (x, l), textcoords="offset points",
                xytext=(6, 8), fontsize=8)
ax.set_xlabel("预训练轮次")
ax.set_ylabel("loss (nats)")
ax.set_xticks(ep)
ax.set_title("语言模型把有效词表压到 81")
ax.grid(alpha=0.25)

ax = axes[2]
it = np.arange(len(acc))
ax.plot(it, acc, "o-", color="#2b6cb0", label="实测准确率")
fit = acc[-1] - gap[0] * ratios[0] ** it
ax.plot(it, fit, "--", color="#c53030",
        label="几何拟合 $r=%.2f$" % ratios[0])
ax.set_xlabel("伪标签迭代次数")
ax.set_ylabel("测试准确率 (%)")
ax.set_title("自训练在决策边界附近收敛")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_semi_supervised_sentiment.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_semi_supervised_sentiment.png")
