# -*- coding: utf-8 -*-
"""
原创性归属的辨析：技术要点重合不等于抄袭，时间戳才是硬证据

参考：苏剑林《关于WhiteningBERT原创性的疑问和沟通》
      https://spaces.ac.cn/archives/8715

把"是否独立原创"拆成两类可量化的证据：
  A. 技术要点重合度：两组方法描述的技术组件集合的 Jaccard 系数
         J = |A ∩ B| / |A ∪ B| .
     方法越简单（组件越少），J 越容易接近 1，因此 J 本身几乎不能证明抄袭。
  B. 时间戳：公开可查的首次发布日。若在 A 公开 Δ 天后 B 才出现，
     用泊松过程近似"独立做出同一工作"的概率
         P_coincide(Δ) = 1 - exp(-lambda * Δ),
     其中 lambda 是该细分方向每天出现同类工作的速率。
     当方法只有一两个组件时，lambda 不小，P 并不接近 0——这正是需要
     作者举证（草稿时间戳、实验记录、评审记录）而不是靠"看起来一样"的原因。

本脚本输出重合度、时间线、不同 lambda 下的巧合概率，以及一个举证清单评分。

运行：python ch11_originality_audit.py
"""

import os
from datetime import date
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1) 技术要点重合度
# ----------------------------------------------------------------------
A = {"PCA 白化", "去均值", "降维", "余弦检索", "取最后两层平均"}
B = {"PCA 白化", "去均值", "降维", "余弦检索", "层间组合实验"}
J = len(A & B) / len(A | B)
print("=== 技术要点对比 ===")
print("A 独有：", sorted(A - B))
print("B 独有：", sorted(B - A))
print("Jaccard 重合度 J = %d/%d = %.3f" % (len(A & B), len(A | B), J))
print("注意：方法只有 5 个组件，J=0.8 时也很难区分'借鉴'与'独立重做'。")

# ----------------------------------------------------------------------
# 2) 时间线
# ----------------------------------------------------------------------
t_blog = date(2021, 1, 11)
t_paper = date(2021, 3, 29)
t_other = date(2021, 4, 5)
d_paper = (t_paper - t_blog).days
d_other = (t_other - t_blog).days
d_gap = (t_other - t_paper).days
print("\n=== 时间线 ===")
print("博客首次公开           ：%s" % t_blog)
print("英文论文上 arXiv       ：%s（+%d 天）" % (t_paper, d_paper))
print("另一篇论文上 arXiv     ：%s（+%d 天，比英文论文晚 %d 天）"
      % (t_other, d_other, d_gap))

# ----------------------------------------------------------------------
# 3) 泊松巧合概率
# ----------------------------------------------------------------------
lams = np.array([0.001, 0.005, 0.01, 0.05, 0.1])   # 每天出现同类工作的速率
print("\n=== 独立做出同一工作的概率上界 1-exp(-lambda*Delta) ===")
print("    lambda(件/天)    Delta=7天    Delta=84天")
for lam in lams:
    print("%12.4f    %8.4f    %9.4f"
          % (lam, 1 - np.exp(-lam * 7), 1 - np.exp(-lam * 84)))

# ----------------------------------------------------------------------
# 4) 举证清单评分（0~1）
# ----------------------------------------------------------------------
items = [
    ("公开时间戳早于对方", 0.35, True),
    ("草稿/提交记录覆盖方法内容", 0.25, False),
    ("实验日志可复现关键数字", 0.20, False),
    ("引用并讨论对方工作", 0.10, True),
    ("给出与对方不同的技术细节", 0.10, False),
]
score_weak = sum(w for _, w, ok in items if ok)
score_strong = sum(w for _, w, ok in items if ok) + items[1][1] + items[2][1] + items[4][1]
print("\n=== 举证清单 ===")
for name, w, ok in items:
    print("[%s] %-24s 权重 %.2f" % ("✓" if ok else " ", name, w))
print("当前材料得分 = %.2f；补齐草稿/日志/细节后 = %.2f（满分 1.00）"
      % (score_weak, score_strong))
print("结论：技术重合度只能提出疑问；能否定性取决于时间戳与过程证据，"
      "而不是方法看起来像不像。")

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

events = [("博客", t_blog, 0), ("arXiv 论文", t_paper, 1), ("另一篇", t_other, 2)]
ys = [0.65, 0.35, 0.15]
for (name, dt, xpos), y in zip(events, ys):
    axes[0].scatter(xpos, y, s=90,
                    color={"博客": "#2b6cb0", "arXiv 论文": "#2f855a", "另一篇": "#c53030"}[name])
    axes[0].annotate("%s\n%s" % (name, dt.isoformat()), (xpos, y),
                     xytext=(6, 8), textcoords="offset points", fontsize=8)
axes[0].plot([0, 2], [0.5, 0.5], "k--", lw=1)
axes[0].set_xticks([0, 1, 2])
axes[0].set_xticklabels(["2021-01-11\n博客", "2021-03-29\narXiv 论文", "2021-04-05\n另一篇"],
                        fontsize=8)
axes[0].set_yticks([])
axes[0].set_ylabel("事件")
axes[0].set_title("时间线：公开时间戳是唯一的硬证据")
axes[0].grid(alpha=0.3, axis="x")

deltas = np.linspace(1, 120, 200)
for lam in (0.001, 0.01, 0.05, 0.1):
    axes[1].plot(deltas, 1 - np.exp(-lam * deltas), label="lambda=%.3f/天" % lam)
axes[1].axvline(7, color="k", ls=":", label="两篇论文相隔 7 天")
axes[1].set_xlabel("时间差 Delta（天）")
axes[1].set_ylabel("独立重复概率上界")
axes[1].set_title("方法越'薄'，巧合概率越高，越需要过程证据")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_11_originality_audit.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_11_originality_audit.png")
