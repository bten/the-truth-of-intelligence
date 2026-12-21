# -*- coding: utf-8 -*-
"""
从 JL 引理看熵不变性 Attention：为什么 scale 里要乘 log n
参考：苏剑林《从JL引理看熵不变性Attention》
      https://spaces.ac.cn/archives/9588

四个数值事实：
  1) JL 引理要求嵌入 n 个向量只需 O(log n) 维，常系数约 8；
  2) n = 512 时 8 log n ≈ 50，与 BERT 的 head_size = 64 同量级；
  3) 固定 /sqrt(d) 的 scale，注意力熵随 n 增大而上升，注意力被摊薄；
  4) 乘上 log(n/512) 后熵被压低：n=65536 时比标准 scale 低 1.52 纳特，
     等效关注的 token 数少约 4.6 倍（熵不变性只是减缓摊薄，并非完全恒定）。

运行：python ch05_jl_entropy_invariant.py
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


def attn_entropy(q, K, d, factor=1.0):
    s = factor * (K @ q) / np.sqrt(d)
    p = np.exp(s - s.max())
    p /= p.sum()
    return -(p * np.log(p + 1e-300)).sum()


# ---------- 1. JL 引理的维度估计 ----------
print("=== JL 引理的维度估计 m ≈ 8 log n 与常用 head_size 的对照 ===")
for n in (128, 512, 2048, 8192, 32768, 100000):
    print("n = %6d: 8*log n = %6.1f" % (n, 8 * np.log(n)))
print("BERT base：hidden = 768, heads = 12 -> head_size = 64，预训练长度 512")

# ---------- 2. 熵随长度的变化 ----------
d = 64
Ks = {n: rng.standard_normal((n, d)) for n in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)}
print("\n=== 固定 d=64、以 n=512 为训练长度：两种 scale 下的注意力熵 ===")
std_H, inv_H = [], []
for n, K in Ks.items():
    h_std, h_inv = [], []
    for _ in range(40):
        q = rng.standard_normal(d)
        h_std.append(attn_entropy(q, K, d, 1.0))
        h_inv.append(attn_entropy(q, K, d, np.log(n) / np.log(512)))
    std_H.append(np.mean(h_std))
    inv_H.append(np.mean(h_inv))
    print("n = %6d: 标准熵 = %.4f（log n = %.4f）, 熵不变性熵 = %.4f"
          % (n, std_H[-1], np.log(n), inv_H[-1]))

print("\n=== 熵相对 log n 的占比 ===")
for n, a, b in zip(Ks.keys(), std_H, inv_H):
    print("n = %6d: 标准 %.4f, 不变性 %.4f" % (n, a / np.log(n), b / np.log(n)))

# ---------- 3. 外推：训练长度 512，测试到 8192 ----------
print("\n=== 长度外推（训练 n=512，测试长度到 8192）===")
for n in (512, 1024, 2048, 4096, 8192):
    K = Ks[n]
    qs = rng.standard_normal((200, d))
    diff = []
    for q in qs:
        p_std = np.exp(K @ q / np.sqrt(d))
        p_inv = np.exp(np.log(n) / np.log(512) * (K @ q) / np.sqrt(d))
        diff.append(np.abs(p_std / p_std.sum() - p_inv / p_inv.sum()).sum() / 2)
    print("n = %5d: 两种 scale 的权重总变差 = %.4f" % (n, np.mean(diff)))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ns = np.array(list(Ks.keys()))

axes[0].semilogx(ns, std_H, "o-", label="标准 1/sqrt(d)")
axes[0].semilogx(ns, inv_H, "s--", label="熵不变性 scale")
axes[0].semilogx(ns, np.log(ns), ":", color="gray", label="log n（上界）")
axes[0].set_xlabel("序列长度 n")
axes[0].set_ylabel("注意力熵")
axes[0].set_title("熵不变性压低熵的增长")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend()

nn = np.logspace(2, 5.5, 100)
axes[1].loglog(nn, 8 * np.log(nn), label="8 log n")
axes[1].axhline(64, color="r", ls="--", label="head_size = 64")
axes[1].axhline(128, color="orange", ls=":", label="head_size = 128")
axes[1].set_xlabel("需要区分的向量数 n")
axes[1].set_ylabel("所需维度")
axes[1].set_title("JL 引理给出的维度预算")
axes[1].grid(alpha=0.3, which="both")
axes[1].legend()

for ax in axes:
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
    ax.yaxis.set_minor_formatter(NullFormatter())

plt.tight_layout()
plt.savefig("fig_07_05_jl_entropy_invariant.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_jl_entropy_invariant.png")
