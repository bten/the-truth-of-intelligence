# -*- coding: utf-8 -*-
"""
CPM-LM：26 亿参数中文 GPT2 的参数账本与上下文条件概率
参考：苏剑林《跟风玩玩目前最大的中文GPT2模型（bert4keras）》
      https://spaces.ac.cn/archives/7912

CPM-LM 的结构与 GPT2 相同，是一个单向语言模型。它的"Few Shot"能力
本质上不是新模块，而是把示例写进上下文后，对条件概率
    P(answer | prompt) = prod_t P(y_t | y_<t, prompt)
做续写。脚本从两个数学结构入手：
  1) 参数账本：V*d 的词嵌入、T*d 的位置嵌入、L*(4d^2+8d^2) 的 Transformer 块；
  2) 上下文学习：把每个示例看成对隐任务 z 的一次似然观测，
     后验 P(z | demos) 随示例数 k 指数集中。
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- 1. 参数账本 ----------------
V, d, L, T = 30000, 2560, 32, 1024
emb = V * d
pos = T * d
attn = L * 4 * d * d
ffn = L * 8 * d * d
total = emb + pos + attn + ffn

print("=== CPM-LM 参数账本（V=%d, d=%d, L=%d, T=%d）===" % (V, d, L, T))
print(f"词嵌入 V*d          = {emb:,}  ({100*emb/total:.2f}%)")
print(f"位置嵌入 T*d        = {pos:,}  ({100*pos/total:.2f}%)")
print(f"Attention 4Ld^2     = {attn:,}  ({100*attn/total:.2f}%)")
print(f"FFN 8Ld^2           = {ffn:,}  ({100*ffn/total:.2f}%)")
print(f"合计                = {total:,}  ({total/1e9:.3f} B)")
print(f"每 token 输出 softmax 乘加：2*V*d = {2*V*d:,} FLOPs")
print("1024 token 序列仅输出头：%.2f GFLOPs" % (1024 * 2 * V * d / 1e9))

# 词表规模的影响
print("\n词表 V   词嵌入参数   占总参数比例")
for VV in [30000, 50000, 100000]:
    e = VV * d
    tot = e + pos + attn + ffn
    print("  %6d   %10s   %.2f%%" % (VV, f"{e:,}", 100 * e / tot))

# 数据/参数比（按 UTF-8 汉字 3 字节估算）
chars = 100e9 / 3.0
print("\n100GB 中文语料 ≈ %.2f B 字；字/参数 ≈ %.2f" % (chars / 1e9, chars / total))

# ---------------- 2. 上下文学习的后验集中 ----------------
rng = np.random.default_rng(20201120)
M, n_label, q = 8, 4, 0.30
perms = np.array([rng.permutation(n_label) for _ in range(M)])
ks = [0, 2, 4, 8, 16, 32, 48]
reps = 3000
accs = []

for k in ks:
    acc = []
    for _ in range(reps):
        z = rng.integers(M)
        post = np.ones(M) / M
        for _ in range(k):
            x = rng.integers(n_label)
            if rng.random() < q:
                y = perms[z, x]
            else:
                y = rng.integers(n_label)
            # 每个示例是一次"弱似然"：以 q 的概率给出真实映射，否则均匀
            lik = np.where(perms[:, x] == y, q + (1 - q) / n_label, (1 - q) / n_label)
            post = post * lik
            post /= post.sum()
        x0 = 0
        label_post = np.array([post[perms[:, x0] == c].sum() for c in range(n_label)])
        acc.append(label_post.max())
    accs.append(float(np.mean(acc)))

# 误差的指数衰减拟合（从 k=2 起）
err = np.array([1 - a for a in accs])
sel = np.array(ks) >= 2
slope, intercept = np.polyfit(np.array(ks)[sel], np.log(err[sel]), 1)
lam = -slope
amp = math.exp(intercept)

print("\n=== 上下文学习：P(z|demos) 的集中（M=%d, q=%.2f, %d 次模拟）===" % (M, q, reps))
print("  k | 准确率 | 误差")
for k, a in zip(ks, accs):
    print("  %2d | %.4f | %.4f" % (k, a, 1 - a))
print("误差拟合 1-acc ≈ %.4f * exp(-%.4f k)" % (amp, lam))
print("1024 token 上下文 / 每个示例约 20 token ≈ %d 个示例" % (1024 // 20))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

labels = ["token\nembedding", "position\nembedding", "attention", "FFN"]
vals = [emb, pos, attn, ffn]
colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
bars = axes[0].bar(labels, np.array(vals) / 1e9, color=colors)
for bar, v in zip(bars, vals):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 "%.2f%%" % (100 * v / total), ha="center", fontsize=8)
axes[0].set_ylabel("parameters (B)")
axes[0].set_title("CPM-LM 2.60B: 97.0% lives in the Transformer blocks")
axes[0].grid(axis="y", alpha=0.3)

ks_arr = np.array(ks)
axes[1].plot(ks_arr, accs, "o-", label="simulated accuracy")
kk = np.linspace(2, 55, 200)
axes[1].plot(kk, 1 - amp * np.exp(-lam * kk), "--", label="fit: 1 - %.3f e$^{-%.4f k}$" % (amp, lam))
axes[1].axvline(1024 // 20, color="gray", ls=":", lw=1)
axes[1].text(1024 // 20 + 0.8, 0.45, "1024-token\ncontext limit", fontsize=8)
axes[1].set_xlabel("number of in-context examples k")
axes[1].set_ylabel("accuracy on the query")
axes[1].set_title("few-shot = posterior concentration over latent tasks")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_03_cpm_params.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_cpm_params.png")
