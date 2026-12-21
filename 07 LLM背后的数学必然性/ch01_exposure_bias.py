# -*- coding: utf-8 -*-
"""
Exposure Bias：局部归一化的误差累积
（苏剑林《Seq2Seq中Exposure Bias现象的浅析与对策》 https://spaces.ac.cn/archives/7259）

Teacher Forcing 最小化
    -log p(y|x) = -Σ_k log p(y_k|x, y_<k),
每个因子都只在自己真实前缀上被训练。于是一个从未出现在训练前缀里的
条件概率（例如 p(d|c)）完全不受目标序列损失约束，却照样参与解码时的
序列排序；这正是 beam size 变大反而选错序列的来源。

本脚本做三件事：
1) 复现两步例子：目标 (a,b) 的损失不变，未训练的 p(d|c) 可以一路把
   竞争序列 (c,d) 推到 0.36，超过目标的 0.33；
2) 计算 beam=1 / beam=2 的选择；
3) 用精确的 n 步马尔可夫链分布测量"每步 TV=ε"如何在自由运行中累积。

运行：python ch01_exposure_bias.py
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

rng = np.random.default_rng(7259)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 两步局部归一化例子
# ----------------------------------------------------------------------
p_a, p_c = 0.60, 0.40
p_b_a, p_d_a = 0.55, 0.45
p_b_c = 0.10


def seq_probs(p_d_c):
    """返回 (a,b),(a,d),(c,b),(c,d) 的局部归一化概率。"""
    ab = p_a * p_b_a
    ad = p_a * p_d_a
    cb = p_c * p_b_c
    cd = p_c * p_d_c
    return np.array([ab, ad, cb, cd])


grid = np.linspace(0.0, 1.0, 1001)
target = np.array([seq_probs(x)[0] for x in grid])
compet = np.array([seq_probs(x)[3] for x in grid])
cross = grid[np.argmax(compet > target)]

probs_before = seq_probs(0.1)
probs_after = seq_probs(0.9)
print("=== 局部归一化与 Exposure Bias ===")
print("p(d|c)=0.1 时四条序列概率 (ab,ad,cb,cd)："
      + " / ".join("%.4f" % v for v in probs_before))
print("p(d|c)=0.9 时四条序列概率 (ab,ad,cb,cd)："
      + " / ".join("%.4f" % v for v in probs_after))
print("目标序列 (a,b) 的概率在 p(d|c) 变化时恒为 %.4f（损失不变）" % probs_before[0])
print("竞争序列 (c,d) 首次超过目标序列的临界 p(d|c) = %.4f" % cross)
print("beam=1 选择 (a,b)；beam=2 选择 (c,d)，得分 %.4f > %.4f"
      % (probs_after[3], probs_after[0]))

# ----------------------------------------------------------------------
# 2. 自由运行下的误差累积：逐步条件分布的 n 重积
# ----------------------------------------------------------------------
# 把每一步简化为"预测正确 / 预测错误"两个结果。Teacher Forcing 只保证
# 每个条件分布的 TV ≤ δ；自由运行时模型把 n 个条件分布连乘，序列层面的
# TV 满足 1 - TV(⊗P, ⊗Q) = (1-δ)^n，即 1-(1-δ)^n。
print("\n=== 自由运行的误差累积（每步条件 TV = δ） ===")
ns = np.arange(1, 21)
curves = {}
for eps in [0.02, 0.05, 0.10]:
    vals = 1.0 - (1.0 - eps) ** ns
    curves[eps] = vals
    print("单步误差 delta=%.2f：n=20 时序列 TV=%.5f，逐 token 期望错误数 n*delta=%.4f，"
          "上界 min(1,n*delta)=%.4f"
          % (eps, vals[-1], 20 * eps, min(1.0, 20 * eps)))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
ax.plot(grid, target, color="#2b6cb0", lw=2, label="目标 $(a,b)$：$p(a)p(b|a)$")
ax.plot(grid, compet, color="#c53030", lw=2, label="竞争 $(c,d)$：$p(c)p(d|c)$")
ax.axvline(cross, color="#2f855a", ls="--", lw=1.2)
ax.set_xlabel("未训练的 $p(d|c)$")
ax.set_ylabel("序列概率")
ax.set_title("目标损失不变，竞争序列却可反超")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
labels = ["(a,b)", "(a,d)", "(c,b)", "(c,d)"]
xpos = np.arange(4)
ax.bar(xpos - 0.18, probs_before, width=0.36, color="#2b6cb0", label="$p(d|c)=0.1$")
ax.bar(xpos + 0.18, probs_after, width=0.36, color="#c53030", label="$p(d|c)=0.9$")
ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_ylabel("序列概率")
ax.set_title("beam=2 会选中 $(c,d)$")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
for eps, vals in curves.items():
    ax.plot(ns, vals, "o-", ms=3, lw=1.5, label="delta=%.2f" % eps)
    ax.plot(ns, ns * eps, ls=":", lw=1.0, color="gray")
ax.set_xlabel("自由运行步数 $n$")
ax.set_ylabel("序列分布 $TV$")
ax.set_title("每步小误差在自由运行中复合累积")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_01_exposure_bias.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_01_exposure_bias.png")
