# -*- coding: utf-8 -*-
"""LIC2020 基线背后的统一数学结构：抽取任务 = 在候选集合上打分，再用因子分解把集合压回线性。

阅读理解：答案是 (start, end) 区间，候选数 n(n+1)/2，指针式分解只需 O(nd)。
关系抽取：predicate 与 object 字段的笛卡尔积 P x O 被拆成 P*O 个独立标签。
事件抽取：(event_type, role, argument) 三元组被压成 token 级 E*R 类标注。
这三步都是同一个动作：把组合爆炸的候选集合，用条件独立/因子分解改写为线性输出层。
"""

import os
import unicodedata
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["axes.unicode_minus"] = False
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
except Exception:
    pass

out_dir = os.path.dirname(os.path.abspath(__file__))

print("=== LIC2020 三类抽取任务的候选空间 ===")

# 阅读理解：n 个 token 的连续区间数
n = 512
spans = n * (n + 1) // 2
print("阅读理解 n=%d：候选区间=%d；指针分数=2n=%d；比值=%.2f"
      % (n, spans, 2 * n, spans / (2 * n)))

# 关系抽取：P 个 predicate、每个 O 个 object 字段、V 个候选 object
P, O, V = 50, 4, 1000
joint = P * O * V
decomp = P * O
print("关系抽取 P=%d,O=%d,V=%d：联合类别=%d；分解后类别=%d；压缩比=%.0f"
      % (P, O, V, joint, decomp, joint / decomp))

# 事件抽取：E 个事件类型、R 个角色、n 个 token
E, R, ne = 10, 8, 128
spans_e = ne * (ne + 1) // 2
triples = E * R * spans_e
token_scores = ne * E * R
print("事件抽取 E=%d,R=%d,n=%d：三元组候选=%d；token 级分数=%d；压缩比=%.2f"
      % (E, R, ne, triples, token_scores, triples / token_scores))

# 分词器 rematch：组合字符与预组合字符在码点上不同
s1 = "\u00e0"              # à
s2 = "a\u0300"             # a + combining grave
print("\nUnicode：'à' 与 'a+combining' 直接相等=%s；NFC 后相等=%s；码点长度=%d/%d"
      % (s1 == s2, unicodedata.normalize("NFC", s1) == unicodedata.normalize("NFC", s2),
         len(s1), len(s2)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

ax = axes[0]
ns = np.array([32, 64, 128, 256, 512, 1024])
ax.loglog(ns, ns * (ns + 1) / 2, "o-", lw=2, label=r"区间候选 $n(n+1)/2$")
ax.loglog(ns, 2 * ns, "s-", lw=2, label=r"指针分数 $2n$")
ax.set_xlabel("序列长度 n")
ax.set_ylabel("数量")
ax.set_title("区间候选 vs 指针分解")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
labels = ["关系\n联合", "关系\n分解", "事件\n三元组", "事件\ntoken"]
vals = [joint, decomp, triples, token_scores]
colors = ["C0", "C0", "C2", "C2"]
bars = ax.bar(labels, vals, color=colors)
ax.set_yscale("log")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.2, "%d" % v,
            ha="center", fontsize=8)
ax.set_ylabel("输出单元数（log）")
ax.set_title("因子分解把组合空间压回线性")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_13_lic2020.png"), dpi=150)
print("\n图已保存：fig_07_13_lic2020.png")
