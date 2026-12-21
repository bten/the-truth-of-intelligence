# -*- coding: utf-8 -*-
"""
作为无限维线性 Attention 的标准 Attention
参考：苏剑林《Transformer升级之路：5、作为无限维的线性Attention》
      https://spaces.ac.cn/archives/8601

三种把 exp(q·k) 写成内积的方案：
  1) 随机投影：Performer，ω ~ N(0, I)，m 个样本；
  2) 泰勒展开：截断到 n 阶，特征维度 C(d+n, n)；
  3) 指数定义：exp(u) ≈ (1 + u/m)^m，即 (1 + q/√m)^{⊗m} 与 (1 + k/√m)^{⊗m} 的内积。
脚本比较三者的核近似误差，并说明"无限维"如何解释标准 Attention 的秩。
"""

import itertools
import math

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


def taylor_features(X, deg):
    """把 x 映射成所有 |c|<=deg 的多项式特征 x^c/√(c!)"""
    d = X.shape[1]
    cols = [np.ones(len(X))]
    for m in range(1, deg + 1):
        for comb in itertools.combinations_with_replacement(range(d), m):
            cnt = np.array([comb.count(i) for i in range(d)])
            scale = 1.0 / math.sqrt(np.prod([math.factorial(c) for c in cnt]))
            cols.append(np.prod(X ** cnt, axis=1) * scale)
    return np.stack(cols, axis=1)


def performer_features(X, m, seed=0):
    """phi(x) = exp(W^T x - |x|^2/2)/sqrt(m)，W 为随机投影（同一 seed 保证 q、k 共用 W）"""
    r = np.random.default_rng(seed)
    W = r.standard_normal((X.shape[1], m))
    return np.exp(X @ W - 0.5 * (X ** 2).sum(1, keepdims=True)) / np.sqrt(m)


q = rng.standard_normal(8)
k = rng.standard_normal(8)
u = float(q @ k)
exact = math.exp(u)

# 单个 (q,k) 对的误差方差很大，统一在 256 对随机向量上取平均
# 取 q,k ~ N(0, I/d)，使 u = q·k 的量级为 O(1)
rp = np.random.default_rng(5)
QQ = rp.standard_normal((256, 8)) / np.sqrt(8)
KK = rp.standard_normal((256, 8)) / np.sqrt(8)
UU = (QQ * KK).sum(1)
EX = np.exp(UU)


def relerr(approx):
    """用平均 exp(q·k) 归一，避免 u 很负时相对误差爆炸"""
    return float(np.mean(np.abs(approx - EX)) / np.mean(EX))


print("=== 核近似误差（256 对随机 q,k 的平均相对误差）===")
for deg in (0, 1, 2):
    n_dim = taylor_features(QQ[:1], deg).shape[1]
    val = relerr((taylor_features(QQ, deg) * taylor_features(KK, deg)).sum(1))
    print("  泰勒 %d 阶（%3d 维）：%.3e" % (deg, n_dim, val))
for m in (8, 32, 128):
    print("  Performer m=%3d：      %.3e"
          % (m, relerr((performer_features(QQ, m) * performer_features(KK, m)).sum(1))))
for m in (8, 32, 128):
    print("  指数定义 m=%3d：      %.3e" % (m, relerr((1 + UU / m) ** m)))

# ---------- 秩的对比 ----------
n, d = 128, 8
Q = rng.standard_normal((n, d))
K = rng.standard_normal((n, d))
S = np.exp(Q @ K.T)
P = S / S.sum(1, keepdims=True)
lin = np.maximum(Q, 0) @ np.maximum(K, 0).T
tz = taylor_features(Q, 2) @ taylor_features(K, 2).T
pf = performer_features(Q, 32) @ performer_features(K, 32).T


def rank(A, tol=1e-8):
    return int((np.linalg.svd(A, compute_uv=False) > tol * np.linalg.svd(A, compute_uv=False)[0]).sum())


print("\n=== 注意力矩阵的秩（n=%d, d=%d）===" % (n, d))
print("  softmax(QK^T)：%d（可满秩，指数运算能升秩）" % rank(P))
print("  线性 relu(Q)relu(K)^T：%d（不超过 d）" % rank(lin))
print("  泰勒 2 阶（45 维）：%d" % rank(tz))
print("  Performer（32 维）：%d" % rank(pf))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

ms = np.array([2, 4, 8, 16, 32, 64, 128, 256])
err_t = [relerr((1 + UU / m) ** m) for m in ms]
err_p = [relerr((performer_features(QQ, m) * performer_features(KK, m)).sum(1)) for m in ms]
axes[0].loglog(ms, err_t, "s-", label="指数定义 (1+u/m)^m")
axes[0].loglog(ms, np.maximum(err_p, 1e-16), "o-", label="Performer 随机投影")
degs = np.array([0, 1, 2, 3])
dims = [taylor_features(QQ[:1], k).shape[1] for k in degs]
err_tay = [relerr((taylor_features(QQ, k) * taylor_features(KK, k)).sum(1)) for k in degs]
axes[0].loglog(dims, err_tay, "^-", label="泰勒展开（阶数 0..3）")
axes[0].set_xlabel("特征维度 m")
axes[0].set_ylabel("核近似相对误差")
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].set_title("线性化 = 有限维截断，维度越大越接近 exp")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend(fontsize=8)

names = ["softmax\n(QK^T)", "线性\nrelu·relu", "泰勒 2 阶\n(45 维)", "Performer\n(32 维)"]
axes[1].bar(names, [rank(P), rank(lin), rank(tz), rank(pf)], color=["#444", "#888", "#c66", "#66c"])
axes[1].axhline(d, color="r", ls=":", label="d = %d 的上限" % d)
axes[1].set_ylabel("注意力矩阵的秩")
axes[1].set_title("标准 Attention 可以升秩，线性 Attention 被维度卡死")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_05_infinite_dim_linear_attention.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_infinite_dim_linear_attention.png")
