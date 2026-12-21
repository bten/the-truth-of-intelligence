# -*- coding: utf-8 -*-
"""
DGCNN：膨胀卷积的感受野与阅读理解跨度
（苏剑林《开源一版DGCNN阅读理解问答模型（Keras版）》 https://spaces.ac.cn/archives/6906）

膨胀卷积第 l 层的感受野递推为 R_l = R_{l-1} + (k-1) d_l。
取 k=3、d_l=2^{l-1}，则 R_L = 2^{L+1}-1：深度每加一层，感受野翻倍。
阅读理解再把这个感受野压成 (start, end) 两个指针；若两个 softmax 独立归一化，
概率会漏到 j<i 的非法跨度上。本脚本核验这两条结构。

运行：python ch01_dgcnn_receptive_field.py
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

rng = np.random.default_rng(6906)
out_dir = os.path.dirname(os.path.abspath(__file__))

K = 3
print("=== 膨胀卷积的感受野：R_L = 1 + (k-1)(2^L-1) = 2^{L+1}-1 ===")
R = 1
rows = []
for l in range(1, 9):
    d = 2 ** (l - 1)
    R += (K - 1) * d
    rows.append((l, d, R, 1 + (K - 1) * l))
    print("L=%d  dilation=%2d  感受野=%3d  标准卷积同深度=%3d" % (l, d, R, 1 + (K - 1) * l))

print("\n=== 覆盖长度 n 所需的深度 ===")
for n in [32, 64, 128, 256, 512, 1024]:
    Lmin = int(np.ceil(np.log2((n + 1) / 2.0)))
    Rmin = 2 ** (Lmin + 1) - 1
    Lstd = int(np.ceil((n - 1) / 2.0))
    print("n=%4d：膨胀 L=%d（R=%d），标准卷积 L=%d，深度比 %.1f"
          % (n, Lmin, Rmin, Lstd, Lstd / Lmin))

print("\n=== 膨胀核的网格是否覆盖所有偏移 ===")
for L in [2, 3, 4, 5]:
    reach = {0}
    for l in range(L):
        d = 2 ** l
        reach = {x + off for x in reach for off in (-d, 0, d)}
    R = 2 ** (L + 1) - 1
    full = set(range(-(R - 1) // 2, (R - 1) // 2 + 1))
    print("L=%d：可达偏移 %d 个，完整区间 %d 个，缺口 %d"
          % (L, len(reach), len(full), len(full - reach)))

print("\n=== 跨度归一化：独立双 softmax 会漏概率到 j<i ===")


def span_stats(n, seed_scale=1.0):
    s = rng.normal(size=n) * seed_scale
    e = rng.normal(size=n) * seed_scale
    logits = s[:, None] + e[None, :]
    valid = np.tril(np.ones((n, n), dtype=bool))
    # 精确联合：只在 i<=j 上归一化
    Z = np.exp(logits[valid]).sum()
    P = np.zeros((n, n))
    P[valid] = np.exp(logits[valid]) / Z
    ps = P.sum(axis=1)
    pe = P.sum(axis=0)
    Q = np.outer(ps, pe)                 # 边缘乘积
    Qn = Q / Q.sum()
    inv_q = Q[~valid].sum()
    # 两个独立 softmax 的外积
    Rs = np.exp(s - s.max()); Rs /= Rs.sum()
    Re = np.exp(e - e.max()); Re /= Re.sum()
    Rm = np.outer(Rs, Re)
    inv_r = Rm[~valid].sum()
    tv_q = 0.5 * np.abs(P - Qn).sum()
    tv_r = 0.5 * np.abs(P - Rm).sum()
    return valid.sum(), inv_q, inv_r, tv_q, tv_r


span_ns = [8, 16, 32, 64]
stats = {n: span_stats(n) for n in span_ns}
for n in span_ns:
    spans, inv_q, inv_r, tv_q, tv_r = stats[n]
    print("n=%2d：合法跨度=%4d，边缘乘积非法质量=%.4f，双 softmax 非法质量=%.4f，TV=%.4f/%.4f"
          % (n, spans, inv_q, inv_r, tv_q, tv_r))

print("\n=== 精确归一化的计算量 ===")
for n in [64, 128, 256, 512]:
    print("n=%3d：跨度数 n(n+1)/2=%6d；逐跨度 O(n^2)，边缘后缀和 O(n)" % (n, n * (n + 1) // 2))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
Ls = np.arange(1, 9)
ax.plot(Ls, [r[2] for r in rows], "o-", label="膨胀卷积 $2^{L+1}-1$", color="#C44E52")
ax.plot(Ls, [r[3] for r in rows], "s--", label="标准卷积 $1+2L$", color="#4C72B0")
ax.set_yscale("log")
ax.set_xlabel("层数 L")
ax.set_ylabel("感受野")
ax.set_title("膨胀卷积：感受野随深度指数增长")
ax.legend()
ax.grid(alpha=0.3, which="both")

ax = axes[1]
L = 4
reach = {0}
for l in range(L):
    d = 2 ** l
    reach = {x + off for x in reach for off in (-d, 0, d)}
R = 2 ** (L + 1) - 1
offs = np.arange(-(R - 1) // 2, (R - 1) // 2 + 1)
ax.vlines(offs, 0, [1 if o in reach else 0.2 for o in offs],
          colors=["#4C72B0" if o in reach else "#C44E52" for o in offs])
ax.set_xlabel("相对偏移")
ax.set_ylabel("是否可达")
ax.set_title(f"L={L} 的膨胀核覆盖全部 {R} 个偏移")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ns = span_ns
inv_r = [stats[n][2] for n in ns]
inv_q = [stats[n][1] for n in ns]
ax.plot(ns, inv_r, "o-", label="独立双 softmax", color="#C44E52")
ax.plot(ns, inv_q, "s--", label="边缘乘积", color="#4C72B0")
ax.set_xlabel("序列长度 n")
ax.set_ylabel("非法跨度质量")
ax.set_title("独立归一化漏给 j<i 的概率")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_01_dgcnn.png"), dpi=150)
print("\n图已保存：fig_07_01_dgcnn.png")
