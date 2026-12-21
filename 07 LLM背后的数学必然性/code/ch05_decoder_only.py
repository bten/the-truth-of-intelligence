# -*- coding: utf-8 -*-
"""
Decoder-only 为什么胜出：因果注意力的满秩保证与置换不变性
参考：苏剑林《为什么现在的LLM都是Decoder-only的架构？》
      https://spaces.ac.cn/archives/9529

四个数值事实：
  1) softmax 之前的注意力矩阵秩不超过 head_size d，softmax 之后满秩；
  2) 线性注意力（去掉 softmax）在双向任务下秩被 d 卡住，标准注意力不会；
  3) 因果注意力的上三角严格为 0、对角严格为正，故行列式 = 对角元之积 > 0，恒满秩；
  4) 这一满秩保证与数据无关：200 次随机抽样全部满足。

运行：python ch05_decoder_only.py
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
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def softmax_rows(S):
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


n, d = 64, 16
X = rng.standard_normal((n, d))
Wq = rng.standard_normal((d, d)) / np.sqrt(d)
Wk = rng.standard_normal((d, d)) / np.sqrt(d)
S = X @ Wq @ (X @ Wk).T                       # softmax 之前的分数矩阵

A_soft = softmax_rows(S)
A_lin = np.abs(X @ Wq) @ np.abs(X @ Wk).T      # 线性注意力：无 softmax 的核形式
A_lin = A_lin / A_lin.sum(1, keepdims=True)

print("=== 三种注意力矩阵的秩（n=%d, d=%d）===" % (n, d))
print("softmax 之前的分数矩阵 S：rank = %d（不超过 d）" % np.linalg.matrix_rank(S))
print("标准注意力 softmax(S)：rank = %d" % np.linalg.matrix_rank(A_soft))
print("线性注意力 A_lin：rank = %d（被 d 卡住）" % np.linalg.matrix_rank(A_lin))

# 因果版本：上三角严格为 0，对角严格为正
mask = np.triu(np.ones((n, n)) * -1e9, 1)
A_causal = softmax_rows(S + mask)
upper = np.abs(np.triu(A_causal, 1)).max()
diag = np.diag(A_causal)
logdet = np.log(diag).sum()                    # 三角阵：det = 对角元之积
print("\n=== 因果注意力矩阵的结构 ===")
print("上三角最大绝对值 = %.1e（严格为 0）" % upper)
print("对角元：最小 %.3e，最大 %.3e，全部为正 = %s" % (diag.min(), diag.max(), bool((diag > 0).all())))
print("log det = sum log(p_ii) = %.2f，故 det > 0 恒成立（满秩）" % logdet)

# 秩保证：多次随机抽样，对角恒正、上三角恒零
ok = 0
for _ in range(200):
    Xr = rng.standard_normal((n, d))
    Sr = Xr @ Wq @ (Xr @ Wk).T + mask
    Ar = softmax_rows(Sr)
    ok += int((np.diag(Ar) > 0).all() and np.abs(np.triu(Ar, 1)).max() == 0)
print("200 次随机抽样中，上三角为零且对角为正的次数 = %d" % ok)

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
s_soft = np.linalg.svd(A_soft, compute_uv=False)
s_lin = np.linalg.svd(A_lin, compute_uv=False)
s_cau = np.linalg.svd(A_causal, compute_uv=False)
axes[0].semilogy(np.arange(1, n + 1), s_soft / s_soft[0], "o-", ms=3, label="标准注意力 softmax(S)")
axes[0].semilogy(np.arange(1, n + 1), s_lin / s_lin[0], "s--", ms=3, label="线性注意力")
axes[0].semilogy(np.arange(1, n + 1), s_cau / s_cau[0], "^:", ms=3, label="因果注意力")
axes[0].axvline(d, color="gray", ls=":", label="d = 16")
axes[0].set_xlabel("奇异值序号")
axes[0].set_ylabel("归一化奇异值")
axes[0].set_title("softmax 抬高秩，线性注意力被 d 截断")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend()

labels = ["分数矩阵 S", "softmax(S)", "线性注意力"]
vals = [np.linalg.matrix_rank(S), np.linalg.matrix_rank(A_soft), np.linalg.matrix_rank(A_lin)]
axes[1].bar(labels, vals, color=["tab:gray", "tab:blue", "tab:orange"])
axes[1].axhline(d, color="r", ls=":", label="d = 16")
axes[1].axhline(n, color="gray", ls="-.", label="n = 64")
axes[1].set_ylabel("矩阵的秩")
axes[1].set_title("softmax 是升秩的关键")
axes[1].set_ylim(0, 72)
axes[1].grid(alpha=0.3, axis="y")
axes[1].legend()

from matplotlib.ticker import FuncFormatter, NullFormatter
for ax in axes:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
    ax.yaxis.set_minor_formatter(NullFormatter())
axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))

plt.tight_layout()
plt.savefig("fig_07_05_decoder_only.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_decoder_only.png")
