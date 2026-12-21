# -*- coding: utf-8 -*-
"""
Synthesizer：把 token-token 内积换成 Dense / Random 之后，注意力还剩什么
（苏剑林《Google新作Synthesizer：我们还不够了解自注意力》 https://spaces.ac.cn/archives/7430）

标准自注意力的 logits 是双线性的：

    B_std = X Wq Wk^T X^T / sqrt(d),   rank(B_std) <= d

Synthesizer 的两个变体分别把其中一侧"钉死"：

    Dense :  B = X Wa          （把 K 固定成常数，rank(B) <= d）
    Random:  B = R             （Q、K 都是常数，B 与 X 完全无关）

softmax 是逐行的非线性归一化，它会把 logits 的低秩"抹平"，所以
rank(A) 往往仍是 n；真正被削减的是**注意力矩阵作为 X 的函数**的
自由度：Random 的 A 是一个点，Dense 的 A 只通过 d 维瓶颈依赖 X，
标准注意力则依赖 X 的两两内积。

本脚本量化三件事：logits/注意力的秩、A 对 X 的敏感度、以及置换等变性。

运行：python ch05_synthesizer.py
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

rng = np.random.default_rng(7430)
out_dir = os.path.dirname(os.path.abspath(__file__))

n, d = 32, 8
X = rng.normal(size=(n, d))
Wq = rng.normal(size=(d, d)) / np.sqrt(d)
Wk = rng.normal(size=(d, d)) / np.sqrt(d)
Wv = rng.normal(size=(d, d)) / np.sqrt(d)
Wa = rng.normal(size=(d, n)) / np.sqrt(d)
R = rng.normal(size=(n, n))


def softmax_rows(B):
    B = B - B.max(axis=1, keepdims=True)
    E = np.exp(B)
    return E / E.sum(axis=1, keepdims=True)


def logits(kind, X):
    if kind == "std":
        return X @ Wq @ Wk.T @ X.T / np.sqrt(d)
    if kind == "dense":
        return X @ Wa
    return R


def attention(kind, X):
    return softmax_rows(logits(kind, X))


kinds = ["std", "dense", "rand"]
A = {k: attention(k, X) for k in kinds}
Y = {k: A[k] @ X @ Wv for k in kinds}

rank_B = {k: np.linalg.matrix_rank(logits(k, X)) for k in kinds}
rank_A = {k: np.linalg.matrix_rank(A[k]) for k in kinds}

# 对输入的敏感度：扰动 X 的一个元素，看 A 的最大相对变化
delta = 1e-3
sens = {}
for k in kinds:
    Xp = X.copy(); Xp[0, 0] += delta
    sens[k] = np.max(np.abs(attention(k, Xp) - A[k])) / delta

# 置换等变性：打乱 token 顺序，输出应当跟着置换
perm = rng.permutation(n)
perm_err = {}
for k in kinds:
    Yp = attention(k, X[perm]) @ X[perm] @ Wv
    perm_err[k] = np.max(np.abs(Yp - Y[k][perm])) / np.max(np.abs(Y[k]))

# 参数量（单头）
params = {"std": 3 * d * d, "dense": d * n, "rand": n * n}

# logits 的奇异值谱
sv = {k: np.linalg.svd(logits(k, X), compute_uv=False) for k in kinds}

print("=== Synthesizer 的秩结构与输入依赖（n=%d, d=%d）===" % (n, d))
print("rank(B)：std=%d, dense=%d, random=%d"
      % (rank_B["std"], rank_B["dense"], rank_B["rand"]))
print("rank(A)：std=%d, dense=%d, random=%d"
      % (rank_A["std"], rank_A["dense"], rank_A["rand"]))
print("注意力对输入的敏感度 max|dA/dX|：std=%.4f, dense=%.4f, random=%.3e"
      % (sens["std"], sens["dense"], sens["rand"]))
print("置换等变相对误差：std=%.3e, dense=%.3e, random=%.3e"
      % (perm_err["std"], perm_err["dense"], perm_err["rand"]))
print("单头参数量：std=%d, dense=%d, random=%d" % (params["std"], params["dense"], params["rand"]))
print("logits 第 d 与 d+1 个奇异值：std %.2e / %.2e, dense %.2e / %.2e"
      % (sv["std"][d - 1], sv["std"][d], sv["dense"][d - 1], sv["dense"][d]))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))

ax = axes[0, 0]
for k, c in [("std", "#2b6cb0"), ("dense", "#2f855a"), ("rand", "#c53030")]:
    ax.plot(np.arange(1, n + 1), np.log10(np.sort(sv[k])[::-1] + 1e-18), "o-", ms=3, color=c, label=k)
ax.axvline(d, color="k", ls=":", lw=1.2)
ax.set_xlabel("奇异值序号"); ax.set_ylabel("$\\log_{10}\\sigma_i(B)$")
ax.set_title("logits 的秩：std/dense 卡在 $d=8$，random 满秩")
ax.legend(fontsize=9); ax.grid(alpha=0.25)

ax = axes[0, 1]
im = ax.imshow(A["std"], cmap="viridis")
ax.set_title("标准注意力 $A=\\mathrm{softmax}(XW_qW_k^\\top X^\\top)$")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

ax = axes[1, 0]
im = ax.imshow(A["rand"], cmap="viridis")
ax.set_title("Random 注意力 $A=\\mathrm{softmax}(R)$：与输入无关")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

ax = axes[1, 1]
width = 0.35
idx = np.arange(3)
ax.bar(idx - width / 2, [sens[k] for k in kinds], width, label="max $|\\partial A/\\partial X|$", color="#2b6cb0")
ax.bar(idx + width / 2, [max(perm_err[k], 1e-18) for k in kinds], width, label="置换等变误差", color="#c53030")
ax.set_yscale("log")
ax.set_yticks([1e-18, 1e-12, 1e-8, 1e-4, 1e-2, 1.0])
ax.set_yticklabels(["1e-18", "1e-12", "1e-8", "1e-4", "1e-2", "1"])
ax.minorticks_off()
ax.set_xticks(idx); ax.set_xticklabels(["std", "dense", "random"])
ax.set_title("去掉 token-token 后，注意力不再「看」输入")
ax.legend(fontsize=9); ax.grid(alpha=0.25, axis="y")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_05_synthesizer.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("图已保存：fig_07_05_synthesizer.png")
