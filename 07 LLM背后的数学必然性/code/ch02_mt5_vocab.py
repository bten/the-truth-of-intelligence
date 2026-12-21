# -*- coding: utf-8 -*-
"""
mT5：Seq2Seq 条件概率与 25 万词表的参数账本
参考：苏剑林《那个屠榜的T5模型，现在可以在中文上玩玩了》
      https://spaces.ac.cn/archives/7867

T5 把一切任务写成条件生成：
    P(y | x) = prod_{t=1}^{|y|} P(y_t | y_<t, x)
mT5 把词表扩到 25 万，T5.1.1 又让输入嵌入共享、输出 softmax 独立，
于是嵌入层参数量为 2*V*d。脚本核算：
  1) mT5-small/base 的参数账本与嵌入占比；
  2) 按词频裁到 3 万词表后省下多少参数与输出头计算；
  3) Zipf 长尾下前 3 万 token 覆盖多少概率质量；
  4) span corruption 的目标长度、压缩比与条件因子数。
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

V = 250112


def t5_params(V, d, L, d_ff):
    """T5.1.1：注意力 4d^2；GEGLU FFN 3*d*d_ff；编码器+解码器各 L 层"""
    per_layer = 4 * d * d + 3 * d * d_ff
    blocks = 2 * L * per_layer
    emb = 2 * V * d          # 输入嵌入共享 + 输出 softmax 独立
    return emb, blocks, emb + blocks


print("=== mT5 参数账本（V=%d）===" % V)
configs = [("small", 512, 8, 1024), ("base", 768, 12, 2048)]
ledger = {}
for name, d, L, d_ff in configs:
    emb, blocks, total = t5_params(V, d, L, d_ff)
    ledger[name] = (d, L, d_ff, emb, blocks, total)
    print("%s: d=%d, L=%d, d_ff=%d" % (name, d, L, d_ff))
    print(f"{name}: 嵌入 {emb:,} ({100*emb/total:.1f}%)；Transformer 块 {blocks:,} "
          f"({100*blocks/total:.1f}%)；合计 {total:,} ({total/1e6:.1f}M)")

# 裁到 3 万词表
print("\n=== 裁到 3 万中文词表 ===")
Vp = 30000
for name, d, L, d_ff in configs:
    _, _, _, emb, blocks, total = ledger[name]
    emb_p, _, total_p = t5_params(Vp, d, L, d_ff)
    print(f"{name}: 嵌入 {emb:,} -> {emb_p:,}；总参数 {total:,} -> {total_p:,}"
          f"（-{100*(1-total_p/total):.1f}%）")

# ---------------- Zipf 覆盖 ----------------
ranks = np.arange(1, V + 1, dtype=float)
print("\n=== Zipf 词表覆盖（V=%d）===" % V)
cover = {}
for s in [1.0, 1.1]:
    w = 1.0 / ranks ** s
    c = np.cumsum(w) / w.sum()
    cover[s] = c
    print("s=%.1f：前 3 万覆盖 %.4f；前 5 万覆盖 %.4f；剩余 %d 词覆盖 %.4f"
          % (s, c[Vp - 1], c[50000 - 1], V - Vp, 1 - c[Vp - 1]))

# ---------------- span corruption ----------------
N, mask_rate, mean_span = 512, 0.15, 3
masked = N * mask_rate
spans = masked / mean_span
print("\n=== span corruption（N=%d, mask=%.2f, 平均跨度=%d）===" % (N, mask_rate, mean_span))
print("被 mask 的 token ≈ %.1f；span 数 ≈ %.1f；目标长度 ≈ %.1f" % (masked, spans, masked))
print("输入/目标压缩比 ≈ %.2f 倍；目标占输入比例 = %.2f%%" % (N / masked, 100 * mask_rate))
print("每样本输出头打分次数：V*|y| ≈ %.2fM；裁到 3 万后 ≈ %.2fM（%.2f 倍）"
      % (V * masked / 1e6, Vp * masked / 1e6, V / Vp))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

vs = np.logspace(3, 6, 120)
for name, color in [("small", "#4c78a8"), ("base", "#f58518")]:
    d, L, d_ff, _, _, _ = ledger[name]
    shares = []
    for vv in vs:
        e, b, _ = t5_params(int(vv), d, L, d_ff)
        shares.append(100 * e / (e + b))
    axes[0].plot(vs, shares, lw=1.6, color=color, label="mT5-%s" % name)
axes[0].axvline(V, color="gray", ls=":", lw=1)
axes[0].axvline(Vp, color="gray", ls=":", lw=1)
axes[0].text(V * 1.1, 40, "250k", fontsize=8)
axes[0].text(Vp * 1.1, 40, "30k", fontsize=8)
axes[0].set_xscale("log")
axes[0].set_xlabel("vocabulary size V")
axes[0].set_ylabel("embedding share (%)")
axes[0].set_title("with a 250k multilingual vocab, embeddings dominate")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend(fontsize=8)

for s, color in [(1.0, "#4c78a8"), (1.1, "#54a24b")]:
    axes[1].plot(ranks, cover[s], lw=1.6, color=color, label="Zipf s=%.1f" % s)
axes[1].axvline(Vp, color="gray", ls=":", lw=1)
axes[1].axhline(cover[1.0][Vp - 1], color="#4c78a8", ls="--", lw=0.8)
axes[1].text(Vp * 1.1, 0.45, "top 30k", fontsize=8)
axes[1].set_xscale("log")
axes[1].set_xlabel("token rank")
axes[1].set_ylabel("cumulative probability mass")
axes[1].set_title("long tail: 30k tokens already cover most occurrences")
axes[1].grid(alpha=0.3, which="both")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_02_mt5_vocab.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_02_mt5_vocab.png")
