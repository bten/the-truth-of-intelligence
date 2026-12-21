# -*- coding: utf-8 -*-
"""
《Attention is All You Need》浅读：为什么可以抛弃 RNN
（苏剑林《〈Attention is All You Need〉浅读》 https://spaces.ac.cn/archives/4765）

脚本量化三件事：
1) RNN 的路径长度随 n 线性增长、无法并行；自注意力一步连通全序列；
2) 自注意力的代价是 O(n^2 d)，与 RNN 的 O(n d^2) 在 n = 2d 处相交；
3) 缩放点积控制 softmax 的饱和度；位置编码是纯注意力捕捉顺序的唯一来源。

运行：python ch05_attention_original.py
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

rng = np.random.default_rng(4765)
out_dir = os.path.dirname(os.path.abspath(__file__))


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


print("=== 路径长度与并行度 ===")
n, d = 512, 64
print("n = %d：RNN 首尾路径长度 = %d，自注意力路径长度 = 1"
      % (n, n - 1))
print("RNN 串行步数 = %d，自注意力串行步数 = 1，比值 = %d"
      % (n - 1, n - 1))

print("\n=== 计算量 ===")
for nn in [128, 512, 1024]:
    rnn = 4 * nn * d * d
    attn = 4 * nn * d * d + 2 * nn * nn * d
    print("n=%4d：RNN %.3e MACs，自注意力 %.3e MACs，比值 = %.4f"
          % (nn, rnn, attn, attn / rnn))
print("二次项与线性项相等的位置 n* = 2d = %d" % (2 * d))

print("\n=== 缩放点积 ===")
n_key, dk = 512, 64
q = rng.normal(size=dk)
K = rng.normal(size=(n_key, dk))
logits = K @ q
logits_scaled = logits / np.sqrt(dk)
A = softmax(logits)
As = softmax(logits_scaled)
Ha = -np.sum(A * np.log(A))
Hs = -np.sum(As * np.log(As))
print("内积标准差：未缩放 = %.4f，缩放后 = %.4f" % (logits.std(), logits_scaled.std()))
print("最大注意力权重：未缩放 = %.6f，缩放后 = %.6f" % (A.max(), As.max()))
print("注意力熵：未缩放 = %.4f nats，缩放后 = %.4f nats（上界 log n = %.4f）"
      % (Ha, Hs, np.log(n_key)))

print("\n=== 位置编码的必要性 ===")
n2, d2 = 12, 16
X = rng.normal(size=(n2, d2))
P = rng.permutation(n2)


def self_attn(Xm, add_pe=False):
    if add_pe:
        pos = np.arange(n2)[:, None]
        k = np.arange(d2)[None, :]
        pe = np.where(k % 2 == 0,
                      np.sin(pos / 10000 ** (k / d2)),
                      np.cos(pos / 10000 ** ((k - 1) / d2)))
        Xm = Xm + pe
    S = Xm @ Xm.T / np.sqrt(d2)
    return softmax(S) @ Xm


Y = self_attn(X)
Yp = self_attn(X[P])
print("无位置编码：注意力输出的置换偏差 = %.3e"
      % np.max(np.abs(Yp - Y[P])))
Ype = self_attn(X, add_pe=True)
Ypep = self_attn(X[P], add_pe=True)
print("加位置编码：置换前后的最大差异 = %.4f" % np.max(np.abs(Ypep - Ype[P])))

Amat = softmax(X @ X.T / np.sqrt(d2))
print("注意力矩阵：行和最大偏差 = %.3e，最大权重 = %.4f，平均熵 = %.4f"
      % (np.max(np.abs(Amat.sum(axis=1) - 1)), Amat.max(),
         np.mean(-np.sum(Amat * np.log(Amat), axis=1))))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
im = ax.imshow(Amat, cmap="viridis")
ax.set_xlabel("key 位置")
ax.set_ylabel("query 位置")
ax.set_title("自注意力矩阵（$n=12$，全连接感受野）")
fig.colorbar(im, ax=ax, fraction=0.046)

ax = axes[1]
ns = np.logspace(np.log10(16), np.log10(4096), 120)
rnn = 4 * ns * d * d
attn = 4 * ns * d * d + 2 * ns ** 2 * d
ax.loglog(ns, rnn, label="RNN：$O(nd^2)$", color="#4C72B0", lw=2)
ax.loglog(ns, attn, label="自注意力：$O(nd^2+n^2d)$", color="#C44E52", lw=2)
ax.axvline(2 * d, ls="--", color="gray", lw=1)
ax.text(2 * d * 1.1, rnn.min() * 2, "n = 2d", fontsize=9)
ax.set_xlabel("序列长度 n")
ax.set_ylabel("每层 MACs")
ax.set_title("二次项追平线性项的位置")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ds = [8, 32, 128, 512]
ent_raw, ent_scaled = [], []
for dkk in ds:
    qq = rng.normal(size=dkk)
    KK = rng.normal(size=(n_key, dkk))
    lg = KK @ qq
    ent_raw.append(-np.sum(softmax(lg) * np.log(softmax(lg))))
    ent_scaled.append(-np.sum(softmax(lg / np.sqrt(dkk)) *
                             np.log(softmax(lg / np.sqrt(dkk)))))
xpos = np.arange(len(ds))
ax.bar(xpos - 0.2, ent_raw, width=0.4, label="不缩放", color="#C44E52")
ax.bar(xpos + 0.2, ent_scaled, width=0.4, label="除以 $\\sqrt{d_k}$", color="#4C72B0")
ax.axhline(np.log(n_key), ls=":", color="gray", lw=1)
ax.set_xticks(xpos)
ax.set_xticklabels(ds)
ax.set_xlabel("$d_k$")
ax.set_ylabel("注意力熵（nats）")
ax.set_title("缩放把 softmax 从饱和拉回")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_05_attention_original.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_attention_original.png")
