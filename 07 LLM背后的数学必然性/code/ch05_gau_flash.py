# -*- coding: utf-8 -*-
"""
FLASH / GAU：把 GLU 与 Attention 融合，单头 + relu² 就够了
参考：苏剑林《FLASH：可能是近来最有意思的高效Transformer设计》
      https://spaces.ac.cn/archives/8934

GAU 的结构是 O = (U ⊙ A V) Wo，其中
  A = relu²(Q Kᵀ) / (n√s)，U = φ(X Wu)，V = φ(X Wv)。
它是 GLU-FFN 与 Attention 的统一：A = I 退化为 GLU-FFN，U ≡ 1 退化为注意力。
脚本验证两个退化，并比较 relu² 与 softmax 的稀疏性。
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
    plt.rcParams['mathtext.fontset'] = 'cm'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)
n, d, s = 64, 32, 64

X = rng.standard_normal((n, d))
Wu = rng.standard_normal((d, 2 * d)) / np.sqrt(d)
Wv = rng.standard_normal((d, 2 * d)) / np.sqrt(d)
Wo = rng.standard_normal((2 * d, d)) / np.sqrt(d)
Wq = rng.standard_normal((d, s)) / np.sqrt(d)
Wk = rng.standard_normal((d, s)) / np.sqrt(d)


def relu2(x):
    return np.maximum(x, 0) ** 2


def softmax_rows(A):
    A = A - A.max(1, keepdims=True)
    E = np.exp(A)
    return E / E.sum(1, keepdims=True)


def entropy_rows(A):
    return float(np.mean(-(A * np.log(A + 1e-300)).sum(1)))


U = relu2(X @ Wu)
V = relu2(X @ Wv)
S = (X @ Wq) @ (X @ Wk).T / np.sqrt(s)   # GAU 的 1/√s 可以吸收进 Q、K 的仿射变换
A = relu2(S) / (n * np.sqrt(s))
A_soft = softmax_rows(S)

O_gau = (U * (A @ V)) @ Wo
O_glu = (U * V) @ Wo
O_unity = (np.ones_like(U) * (A @ V)) @ Wo

print("=== 两个退化关系 ===")
print("  A = I 时 (U⊙AV)Wo 与 GLU-FFN 的最大误差：%.2e"
      % (np.abs((U * (np.eye(n) @ V)) @ Wo - O_glu).max()))
print("  U ≡ 1 时 (U⊙AV)Wo 与纯注意力 A V Wo 的最大误差：%.2e"
      % (np.abs(O_unity - (A @ V) @ Wo).max()))

print("\n=== relu² 与 softmax 的稀疏性（n=%d, s=%d）===" % (n, s))
print("  score 为负的比例：%.1f%%" % (100 * (S < 0).mean()))
print("  relu² 注意力矩阵中精确为 0 的比例：%.1f%%" % (100 * (relu2(S) == 0).mean()))
print("  softmax 注意力矩阵中最小的权重：%.3e（永远为正）" % A_soft.min())
print("  平均熵：relu² %.3f，softmax %.3f（上限 log n = %.3f）"
      % (entropy_rows(A / A.sum(1, keepdims=True)), entropy_rows(A_soft), np.log(n)))
print("  score 矩阵的显存：多头 h=12 时为 12n²，GAU 单头为 n²")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

idx = np.arange(n)
axes[0].semilogy(idx, A[0] + 1e-14, "o-", ms=3, label="relu^2 归一化后（0 记为 1e-14）")
axes[0].semilogy(idx, A_soft[0], "s-", ms=3, label="softmax")
axes[0].axhline(1e-14, color="gray", ls=":")
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].set_xlabel("key 的位置 j")
axes[0].set_ylabel("注意力权重")
axes[0].set_title("relu^2 把约一半的注意力精确置零")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, which="both")

betas = np.linspace(0.2, 3.0, 24)
zero_frac = [100 * (relu2(b * S) == 0).mean() for b in betas]
ent_r = [entropy_rows(np.maximum(b * S, 0) ** 2 / np.maximum((np.maximum(b * S, 0) ** 2).sum(1, keepdims=True), 1e-30))
         for b in betas]
ent_s = [entropy_rows(softmax_rows(b * S)) for b in betas]
axes[1].plot(betas, zero_frac, "o-", label="relu^2 的零占比 (%)")
axes[1].plot(betas, ent_r, "^-", label="relu^2 的平均熵")
axes[1].plot(betas, ent_s, "s--", label="softmax 的平均熵")
axes[1].axhline(np.log(n), color="gray", ls=":", label="log n")
axes[1].set_xlabel("logit 整体温度 β")
axes[1].set_ylabel("比例 (%) 或熵 (nat)")
axes[1].set_title("温度越大，relu^2 越稀疏、熵越低")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_05_gau_flash.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_gau_flash.png")
