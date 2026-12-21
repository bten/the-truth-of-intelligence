# -*- coding: utf-8 -*-
"""
MEMM：局部归一化为什么必然产生标注偏置（label bias）
（苏剑林《CRF用过了，不妨再了解下更快的MEMM？》 https://spaces.ac.cn/archives/7213）

线性链 CRF 对整条路径做一次 softmax：
    P_CRF(y|x) = exp(Σ_k f(y_k;x) + Σ_k g(y_{k-1},y_k)) / Z,
    Z = Σ_{y_1..y_n} exp(·)。
MEMM 则把同一个分子按前缀逐项归一化：
    P_MEMM(y|x) = Π_k softmax_{y_k}[g(y_{k-1},y_k)+f(y_k;x)].
两者的分子完全相同，差别只在分母：CRF 用全局 Z，MEMM 用逐位置的
Z_k(y_{k-1})。由此产生的梯度差别是结构性的：

    ∂(-log P_MEMM)/∂f_k[a] = 1[a=y_k] - p(a | x, y_{k-1}),
    ∂(-log P_CRF )/∂f_k[a] = 1[a=y_k] - p(y_k=a | x).

MEMM 的梯度只看"当前前缀下的局部条件概率"；一旦转移项把该条件概率
推到 1，梯度就消失，输入 x 再也无法纠正它。CRF 的梯度看全局边缘，
后续观测可以把边缘拉回来。本脚本用一个 3 步、2 标签的例子量化这一点。

运行：python ch21_memm_label_bias.py
"""

import os
import itertools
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

out_dir = os.path.dirname(os.path.abspath(__file__))


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def logsumexp(z):
    m = np.max(z)
    return m + np.log(np.exp(z - m).sum())


def local_prob(path, f, S):
    n = f.shape[0]
    p = softmax(f[0])[path[0]]
    for k in range(1, n):
        p *= softmax(S[path[k - 1]] + f[k])[path[k]]
    return p


def all_paths(n, K=2):
    return list(itertools.product(range(K), repeat=n))


def crf_probs(f, S):
    paths = all_paths(f.shape[0])
    scores = []
    for y in paths:
        s = f[0, y[0]]
        for k in range(1, len(y)):
            s += S[y[k - 1], y[k]] + f[k, y[k]]
        scores.append(s)
    scores = np.array(scores)
    lse = logsumexp(scores)
    return paths, np.exp(scores - lse), lse


def memm_probs(f, S):
    paths = all_paths(f.shape[0])
    return paths, np.array([local_prob(y, f, S) for y in paths])


n, K = 3, 2
# 转移把 1→1 推到极强、1→0 压得很低，最后一位的观测却强烈要求 0
f = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]])
S = np.array([[0.0, 0.0], [-6.0, 6.0]])
true_path = (1, 1, 0)

paths, p_crf, _ = crf_probs(f, S)
_, p_memm = memm_probs(f, S)
idx = paths.index(true_path)

print("=== 局部归一化 vs 全局归一化（3 步，2 标签） ===")
print("两条分布都严格归一：Σp_MEMM=%.15f，Σp_CRF=%.15f"
      % (p_memm.sum(), p_crf.sum()))
print("目标路径 (1,1,0)：MEMM %.6f，CRF %.6f" % (p_memm[idx], p_crf[idx]))
print("两条路径分布的 TV = %.6f"
      % (0.5 * np.abs(p_memm - p_crf).sum()))

# 目标路径在 y_2=1 处的发射分数梯度
# MEMM：p(y2=1 | x, y1=1) = sigmoid(6)
p_local_y2 = softmax(S[1] + f[1])[1]
grad_memm = 1.0 - p_local_y2
# CRF：全局边缘 p(y2=1 | x)
p_marg_y2 = sum(p for y, p in zip(paths, p_crf) if y[1] == 1)
grad_crf = 1.0 - p_marg_y2

print("\n=== 同一参数点上的梯度 ===")
print("MEMM 局部条件 p(y2=1|x,y1=1) = %.6f，梯度 = %.6e"
      % (p_local_y2, grad_memm))
print("CRF 全局边缘 p(y2=1|x) = %.6f，梯度 = %.6e"
      % (p_marg_y2, grad_crf))
print("CRF / MEMM 梯度比 = %.2f 倍" % (grad_crf / grad_memm))

# 扫描转移强度，看局部梯度如何被"吃掉"
strengths = np.linspace(0.0, 10.0, 41)
gm, gc = [], []
for s in strengths:
    S2 = np.array([[0.0, 0.0], [-6.0, s]])
    _, pm = memm_probs(f, S2)
    _, pc, _ = crf_probs(f, S2)
    gm.append(1.0 - softmax(S2[1] + f[1])[1])
    gc.append(1.0 - sum(p for y, p in zip(paths, pc) if y[1] == 1))
gm, gc = np.array(gm), np.array(gc)

# 复杂度：局部归一化有 n 个彼此独立的 softmax，全局归一化需要 n 步递推
print("\n=== 归一化的计算结构 ===")
print("MEMM：%d 个独立 softmax，串行深度 1；CRF：前向-后向递推，串行深度 %d"
      % (n, n))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
xpos = np.arange(len(paths))
labels = ["".join(str(v) for v in y) for y in paths]
ax.bar(xpos - 0.18, p_memm, width=0.36, color="#2b6cb0", label="MEMM（局部）")
ax.bar(xpos + 0.18, p_crf, width=0.36, color="#c53030", label="CRF（全局）")
ax.set_xticks(xpos)
ax.set_xticklabels(labels, fontsize=8)
ax.set_xlabel("路径 $(y_1y_2y_3)$")
ax.set_ylabel("概率")
ax.set_title("分子相同，分母不同：路径概率重排")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
ax.plot(strengths, gm, color="#2b6cb0", lw=2, label="MEMM 局部梯度 $1-p(y_2|y_1)$")
ax.plot(strengths, gc, color="#c53030", lw=2, label="CRF 边缘梯度 $1-p(y_2|x)$")
ax.set_xlabel("转移强度 $g(1\\to1)$")
ax.set_ylabel("对 $f_2(1)$ 的梯度")
ax.set_title("转移越强，局部梯度越接近 0")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
ax.bar(["MEMM", "CRF"], [grad_memm, grad_crf], color=["#2b6cb0", "#c53030"], alpha=0.85)
ax.set_ylabel("梯度大小")
ax.set_title("同一参数点上相差 %.0f 倍" % (grad_crf / grad_memm))
ax.set_yscale("log")
ax.grid(alpha=0.25, axis="y")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_04_21_memm_label_bias.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_04_21_memm_label_bias.png")
