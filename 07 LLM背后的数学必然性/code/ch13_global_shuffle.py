# -*- coding: utf-8 -*-
"""
有限内存下的"全局打乱"：分块 + 纵向打乱 + 横向打乱 到底有多均匀？

参考：苏剑林《有限内存下全局打乱几百G文件（Python）》
      https://spaces.ac.cn/archives/8662

算法（N = m*n 行，内存只放得下 n 行）：
  1) 把文件切成 m 块，每块 n 行；
  2) 每块内部随机置换；
  3) 第 k 轮取每块的第 k 行，随机置换后写出；k = 0..n-1。

可证明的性质：
  * 每个样本落在任一位置的概率都等于 1/N（边缘均匀）；
  * 但可达排列只有 (n!)^m * (m!)^n 个，而全部排列有 N! 个。
    当 N! > (n!)^m (m!)^n 时，"所有排列等概率"不成立。
  * 有趣的是 m=1 与 n=1 都退化为完全均匀，只有中间分块会损失均匀性。

本脚本量化：可达排列数占比、同块相邻率、逆序率，并精确枚举 N=4 的小例子。

运行：python ch13_global_shuffle.py
"""

import os
import math
from collections import Counter
from itertools import permutations, product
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

rng = np.random.default_rng(6)
out_dir = os.path.dirname(os.path.abspath(__file__))

N = 1024

def shuffle_once(m, n, rng):
    """返回一次分块打乱后的序列"""
    arr = np.arange(m * n)
    blocks = arr.reshape(m, n)
    blocks = np.stack([rng.permutation(blocks[b]) for b in range(m)])   # 列内打乱
    out = np.empty((n, m), dtype=int)
    for k in range(n):
        out[k] = rng.permutation(blocks[:, k])                          # 行内打乱
    return out.ravel()

def lfact(n):
    return math.lgamma(n + 1) / math.log(10)

print("=== 可达排列数 vs 全部排列数（N=%d）===" % N)
print("   m     n      log10(N!)   log10(可达)   占比(按 log10)")
ms = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
ratios = []
for m in ms:
    n = N // m
    full = lfact(N)
    reach = m * lfact(n) + n * lfact(m)
    ratios.append(reach / full)
    print("%4d  %4d   %10.2f   %10.2f   %8.4f" % (m, n, full, reach, reach / full))

# ----------------------------------------------------------------------
# 统计量：逆序率、同块相邻率
# ----------------------------------------------------------------------
print("\n=== 打乱质量（每档 300 次模拟）===")
print("   m    逆序率   同块相邻率   均匀基线   比值")
R = 300
inv_rates, adj_rates, baselines = [], [], []
for m in ms:
    n = N // m
    inv, adj = [], []
    for _ in range(R):
        seq = shuffle_once(m, n, rng)
        pos = np.empty(N, dtype=int)
        pos[seq] = np.arange(N)
        i = rng.integers(0, N, size=20000)
        j = rng.integers(0, N, size=20000)
        mask = i != j
        i, j = i[mask], j[mask]
        inv.append(np.mean(pos[i] < pos[j]))           # 对称，均匀时应为 0.5
        same = (seq[:-1] // n) == (seq[1:] // n)
        adj.append(same.mean())
    inv_rates.append(np.mean(inv))
    adj_rates.append(np.mean(adj))
    base = m * (n * (n - 1) / 2) / (N * (N - 1) / 2)
    baselines.append(base)
    print("%4d   %.4f    %.5f     %.5f    %s"
          % (m, inv_rates[-1], adj_rates[-1], base,
             "%.3f" % (adj_rates[-1] / base) if base > 0 else "—"))

# ----------------------------------------------------------------------
# 精确枚举小例子 N=4, m=2, n=2
# ----------------------------------------------------------------------
print("\n=== 精确枚举 N=4, m=2, n=2 ===")
blocks = [np.array([0, 1]), np.array([2, 3])]
counts = Counter()
n_out = 0
for bp in product(permutations([0, 1]), repeat=2):          # 每块内部的 2! 种
    bl = [blocks[b][list(bp[b])] for b in range(2)]
    for rp0 in permutations([0, 1]):                        # 第 0 行横向 2! 种
        for rp1 in permutations([0, 1]):
            row0 = [bl[b][0] for b in rp0]
            row1 = [bl[b][1] for b in rp1]
            counts[tuple(row0 + row1)] += 1
            n_out += 1
probs = np.array(list(counts.values())) / n_out
print("可能输出 %d 种排列（共 4! = 24 种），其中 %d 种从未出现"
      % (len(counts), 24 - len(counts)))
print("单排列概率：最小 %.4f，最大 %.4f，均匀应为 %.4f"
      % (probs.min(), probs.max(), 1 / 24))
kl = sum(p * math.log(p / (1 / 24)) for p in probs)
print("与均匀分布的 KL 散度 = %.4f nat" % kl)

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].semilogx(ms, ratios, "o-", color="#2b6cb0")
axes[0].set_xlabel("分块数 m（N=1024, n=N/m）")
axes[0].set_ylabel("log10(可达排列) / log10(N!)")
axes[0].set_title("可达排列熵：只有 m=1 或 m=N 才等于全局打乱")
axes[0].grid(alpha=0.3, which="both")

axes[1].loglog(ms, adj_rates, "s-", label="实测同块相邻率", color="#dd6b20")
axes[1].loglog(ms, baselines, "--", label="完全随机基线", color="#2f855a")
axes[1].axhline(0.5, color="k", ls=":", label="逆序率 0.5（对称）")
axes[1].set_xlabel("分块数 m")
axes[1].set_ylabel("概率")
axes[1].set_title("同块样本被系统性地拆开：分块打乱并非无偏")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_13_global_shuffle.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_13_global_shuffle.png")
