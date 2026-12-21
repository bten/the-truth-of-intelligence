# -*- coding: utf-8 -*-
"""
BERT 到底慢在哪：把 Attention 与 FFN 的计算量拆开
参考：苏剑林《线性Transformer应该不是你要等的那个模型》
      https://spaces.ac.cn/archives/8610

约定 n 为长度、d 为 head_size、h 为头数（hidden = h·d）。只数矩阵乘法：
  SA  = 4n(hd)² + 2n²(hd)
  FFN = 8n(hd)²
于是 SA > FFN 需要 n > 2hd，二次项真正占主导需要 n > 6hd。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['mathtext.fontset'] = 'cm'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def sa(n, h, d):
    return 4 * n * (h * d) ** 2 + 2 * n ** 2 * h * d


def ffn(n, h, d):
    return 8 * n * (h * d) ** 2


configs = {"BERT-base (h=12, d=64)": (12, 64), "BERT-large (h=16, d=64)": (16, 64)}
ns = np.logspace(np.log10(64), np.log10(16384), 400)

print("=== 计算量拆解 ===")
for name, (h, d) in configs.items():
    n_att = 2 * h * d
    n_quad = 6 * h * d
    n512 = 512
    share = sa(n512, h, d) / (sa(n512, h, d) + ffn(n512, h, d))
    print("%s：" % name)
    print("  n=512 时 Attention 占比 %.1f%%（FFN 占 %.1f%%）"
          % (100 * share, 100 * (1 - share)))
    print("  SA > FFN 的临界长度 n = 2hd = %d" % n_att)
    print("  二次项占主导的临界长度 n = 6hd = %d" % n_quad)

# 线性 Attention 需要把 head_size 放大到 4d 才保住秩
print("\n=== 换成线性 Attention 之后 ===")
for name, (h, d) in configs.items():
    print("%s：n > 16d = %d 时 2n(4d)² 才小于 2n²d" % (name, 16 * d))
print("n=512 时线性 Attention 的每头计算量为 2n(4d)²=%.3e，标准为 2n²d=%.3e"
      % (2 * 512 * (4 * 64) ** 2, 2 * 512 ** 2 * 64))
print("若直接换成线性 Attention，n=512 时计算量反而变为原来的 %.2f 倍"
      % (2 * 512 * (4 * 64) ** 2 / (2 * 512 ** 2 * 64)))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

for name, (h, d) in configs.items():
    share = sa(ns, h, d) / (sa(ns, h, d) + ffn(ns, h, d))
    axes[0].semilogx(ns, 100 * share, label=name)
    axes[0].axvline(2 * h * d, ls=":", lw=1)
    axes[0].axvline(6 * h * d, ls="--", lw=1)
axes[0].axhline(50, color="gray", lw=0.8)
axes[0].text(1600, 52, "n = 2hd", fontsize=8)
axes[0].text(4700, 52, "n = 6hd", fontsize=8)
axes[0].set_xlabel("序列长度 n")
axes[0].set_ylabel("Attention 占单层计算量的比例 (%)")
axes[0].set_title("BERT 的计算量主要来自 FFN 与线性项")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend(fontsize=8)

ratio = 2 * ns ** 2 * h * d / (2 * ns * h * (4 * d) ** 2)
axes[1].semilogx(ns, ratio, label="标准 / 线性（线性用 4d 维）")
axes[1].axhline(1.0, color="gray", ls=":")
axes[1].axvline(16 * d, color="r", ls=":", label="n = 16d = 1024")
axes[1].set_xlabel("序列长度 n")
axes[1].set_ylabel("计算量比值 2n^2·d / (2n·(4d)^2)")
axes[1].set_title("只有 n 上千，线性 Attention 才真正更省")
axes[1].grid(alpha=0.3, which="both")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_05_bert_flops_breakdown.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_bert_flops_breakdown.png")
