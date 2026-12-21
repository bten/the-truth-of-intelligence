# -*- coding: utf-8 -*-
"""
《为什么现在的LLM都是Decoder-only的架构？》FAQ：控制变量与置换不变性
参考：苏剑林《《为什么现在的LLM都是Decoder-only的架构？》FAQ》
      https://spaces.ac.cn/archives/9547

四个数值事实：
  1) GPT 与 UniLM 只差 Attention Mask，参数量完全相同；
  2) T5 这类 Encoder-Decoder 在同等层数下参数量约为 Decoder-only 的两倍，
     “效果更好”与“参数翻倍”无法分离；
  3) n >> d 里的 d 是 head_size 而非 hidden_size，n=512 时 512/64 = 8；
  4) 双向注意力对置换不变，因果注意力不是——三角 mask 本身携带了顺序信息。

运行：python ch05_decoder_only_faq.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter, NullFormatter

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def softmax_rows(S):
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


# ---------- 1. 参数量核算 ----------
print("=== 每层参数量 12 d^2（Attention 4d^2 + FFN 8d^2），d = 768 ===")
d = 768
per_layer = 12 * d * d
for name, layers in (("GPT / UniLM（12 层）", 12), ("T5-base（12 + 12 层）", 24),
                     ("T5 等参数版（6 + 6 层）", 12)):
    print("%s：%.1f M" % (name, layers * per_layer / 1e6))
print("T5-base / GPT 参数量之比 = %.2f" % 2.0)
print("GPT 与 UniLM 的差别只在 mask：二者参数量之比 = %.2f" % 1.0)

# ---------- 2. n >> d 的量级 ----------
print("\n=== n / head_size 的量级 ===")
for name, hidden, heads, n in (("BERT-base", 768, 12, 512), ("GPT-3", 12288, 96, 2048),
                               ("LLaMA2-7B", 4096, 32, 4096)):
    hs = hidden // heads
    print("%s：head_size = %d, n = %d, n/d = %.1f" % (name, hs, n, n / hs))

# ---------- 3. 置换不变性 ----------
print("\n=== 置换敏感性（n=16, d=16）===")
n, dq = 16, 16
X = rng.standard_normal((n, dq))
Wq = rng.standard_normal((dq, dq)) / np.sqrt(dq)
Wk = rng.standard_normal((dq, dq)) / np.sqrt(dq)
perm = rng.permutation(n)
S1 = X @ Wq @ (X @ Wk).T
S2 = X[perm] @ Wq @ (X[perm] @ Wk).T
mask = np.triu(np.ones((n, n)) * -1e9, 1)
diffs = {}
for causal in (False, True):
    A1 = softmax_rows(S1 + (mask if causal else 0))
    A2 = softmax_rows(S2 + (mask if causal else 0))
    o1, o2 = A1 @ X, A2 @ X[perm]
    diffs["因果" if causal else "双向"] = np.abs(o2 - o1[perm]).max()
    print("%s注意力：o2 与 permute(o1) 的最大差 = %.3e"
          % ("因果" if causal else "双向", diffs["因果" if causal else "双向"]))
print("结论：三角 mask 让模型不依赖位置编码也能区分先后顺序")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
names = ["GPT", "UniLM", "T5-base"]
params = [12 * per_layer / 1e6, 12 * per_layer / 1e6, 24 * per_layer / 1e6]
bars = axes[0].bar(names, params, color=["tab:blue", "tab:green", "tab:orange"])
for b, p in zip(bars, params):
    axes[0].text(b.get_x() + b.get_width() / 2, p + 2, "%.0fM" % p, ha="center")
axes[0].set_ylabel("参数量（百万）")
axes[0].set_title("T5 的优势与参数翻倍纠缠在一起")
axes[0].set_ylim(0, 210)
axes[0].grid(alpha=0.3, axis="y")

axes[1].bar(list(diffs.keys()), list(diffs.values()), color=["tab:gray", "tab:blue"])
axes[1].set_yscale("log")
axes[1].set_ylabel("置换前后输出的最大差")
axes[1].set_title("三角 mask 打破置换不变性")
axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
axes[1].yaxis.set_minor_formatter(NullFormatter())
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_05_decoder_only_faq.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_decoder_only_faq.png")
