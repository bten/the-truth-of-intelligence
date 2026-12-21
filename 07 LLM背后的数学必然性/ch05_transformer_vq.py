# -*- coding: utf-8 -*-
"""
Transformer-VQ：VQ 一下 Key，注意力复杂度就变成线性
参考：苏剑林《VQ一下Key，Transformer的复杂度就变成线性了》
      https://spaces.ac.cn/archives/9844

四个数值事实：
  1) 用 one-hot 归属矩阵 Δ 把 exp(Q K̂^T) V 拆成 exp(Q C^T)(Δ^T V)，
     两种算法的结果在浮点精度内完全一致；
  2) 编码表越大，Key 的重构误差与注意力输出误差越小，但误差下降是缓慢的；
  3) 复杂度从 O(n^2 d) 降为 O(n c d)，交叉点在 n ≈ c(1+2dv/d) 量级；
  4) 分块递推的因果 VQ 注意力和逐位置因果注意力逐元素相同。

运行：python ch05_transformer_vq.py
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


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def kmeans(X, c, iters=60):
    """K-Means++ 初始化 + Lloyd 迭代：返回 c 个中心与每个样本的归属 id"""
    first = X[rng.integers(len(X))]
    C = [first]
    d2min = ((X - first) ** 2).sum(1)
    for _ in range(c - 1):
        nxt = X[rng.choice(len(X), p=d2min / d2min.sum())]
        C.append(nxt)
        d2min = np.minimum(d2min, ((X - nxt) ** 2).sum(1))
    C = np.array(C)
    for _ in range(iters):
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
        lab = d2.argmin(1)
        for j in range(c):
            mask = lab == j
            if mask.any():
                C[j] = X[mask].mean(0)
    d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
    return C, d2.argmin(1)


# ---------- 1. “挑出”技巧的精确等价性 ----------
n, d, dv, c = 512, 64, 64, 32
Q, K, V = (rng.standard_normal((n, k)) for k in (d, d, dv))
C, lab = kmeans(K, c)
Kq = C[lab]                                   # K̂ = Δ C
Delta = np.eye(c)[lab]                        # n x c 的 one-hot 矩阵
out_direct = softmax(Q @ Kq.T / np.sqrt(d)) @ V
QC = np.exp(Q @ C.T / np.sqrt(d))
out_pick = (QC @ (Delta.T @ V)) / (QC @ Delta.sum(0))[:, None]
print("=== “挑出”技巧的等价性（n=%d, d=%d, c=%d）===" % (n, d, c))
print("直接算与挑出形式：最大绝对偏差 = %.3e，相对 Frobenius 偏差 = %.3e"
      % (np.abs(out_direct - out_pick).max(),
         np.linalg.norm(out_direct - out_pick) / np.linalg.norm(out_direct)))

# ---------- 2. 编码表大小与近似误差 ----------
print("\n=== 编码表大小 c 对 Key 重构与注意力输出误差的影响（n=1024）===")
n2, G = 1024, 32
centers = rng.standard_normal((G, d))                 # 32 个真实簇中心
true_lab = rng.integers(0, G, n2)
K2 = centers[true_lab] + 0.06 * rng.standard_normal((n2, d))
Q2 = 1.5 * centers[rng.integers(0, G, n2)] + 0.06 * rng.standard_normal((n2, d))
V2 = rng.standard_normal((n2, dv))
ref = softmax(Q2 @ K2.T / np.sqrt(d)) @ V2
errs_key, errs_out = [], []
for cc in (4, 8, 16, 32, 64, 128, 256):
    Cz, labz = kmeans(K2, cc)
    Kz, Dz = Cz[labz], np.eye(cc)[labz]
    QCz = np.exp(Q2 @ Cz.T / np.sqrt(d))
    out = (QCz @ (Dz.T @ V2)) / (QCz @ Dz.sum(0))[:, None]
    ek = np.linalg.norm(K2 - Kz) / np.linalg.norm(K2)
    eo = np.linalg.norm(out - ref) / np.linalg.norm(ref)
    errs_key.append(ek)
    errs_out.append(eo)
    print("c = %3d: Key 重构误差 = %.4f, 注意力输出误差 = %.4f" % (cc, ek, eo))

# ---------- 3. 复杂度 ----------
print("\n=== 每头的乘法次数：标准 O(n^2 d) 与 VQ 的 O(n c d)（c=64, d=dv=64）===")
c0, d0, dv0 = 64, 64, 64
for nn in (512, 1024, 4096, 16384, 65536):
    std = 2 * nn * nn * d0 + 2 * nn * nn * dv0
    vq = 2 * nn * c0 * d0 + 2 * nn * c0 * dv0 + 2 * nn * c0 * dv0
    print("n = %6d: 标准 = %.3e, VQ = %.3e, 加速 = %6.1f 倍" % (nn, std, vq, std / vq))
print("交叉点 n* = c(d+2dv)/2(d+dv) = %.0f" % (c0 * (d0 + 2 * dv0) / (2 * (d0 + dv0))))

# ---------- 4. 因果分块递推 ----------
l, m = 32, 8
nblk = l * m
Qb, Kb, Vb = (rng.standard_normal((nblk, k)) for k in (d, d, dv))
Cb, labb = kmeans(Kb, 16)
Kqb, Db = Cb[labb], np.eye(16)[labb]
mask = np.tril(np.ones((nblk, nblk)))
causal_ref = softmax(Qb @ Kqb.T / np.sqrt(d) + np.where(mask > 0, 0.0, -1e30)) @ Vb
Uh, Uc, out_blk = np.zeros((16, dv)), np.zeros(16), np.zeros_like(Vb)
mask_local = np.triu(np.ones((l, l)) * -1e30, 1)   # 块内因果掩码
for i in range(m):
    sl = slice(i * l, (i + 1) * l)
    e_local = np.exp(Qb[sl] @ Kqb[sl].T / np.sqrt(d) + mask_local)
    e_hist = np.exp(Qb[sl] @ Cb.T / np.sqrt(d))
    out_blk[sl] = (e_local @ Vb[sl] + e_hist @ Uh) / (e_local.sum(1) + e_hist @ Uc)[:, None]
    Uh = Uh + Db[sl].T @ Vb[sl]
    Uc = Uc + Db[sl].sum(0)
print("\n=== 分块递推的因果 VQ 注意力（l=32, m=8, c=16）===")
print("与逐位置因果注意力的最大绝对偏差 = %.3e" % np.abs(out_blk - causal_ref).max())

# ---------- 绘图 ----------
from matplotlib.ticker import FuncFormatter, NullFormatter
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
cs = [4, 8, 16, 32, 64, 128, 256]
axes[0].loglog(cs, errs_key, "o-", label="Key 重构误差")
axes[0].loglog(cs, errs_out, "s--", label="注意力输出误差")

ns = np.logspace(1.7, 5.2, 60)
axes[1].loglog(ns, 2 * ns ** 2 * (d0 + dv0), label="标准注意力 O(n^2 d)")
axes[1].loglog(ns, 2 * ns * c0 * (d0 + 2 * dv0), label="Transformer-VQ O(n c d)")
axes[1].axvline(c0 * (d0 + 2 * dv0) / (2 * (d0 + dv0)), color="gray", ls=":", lw=1.5)

pairs = [("编码表大小 c", "相对 Frobenius 误差", "VQ 的近似精度随 c 缓慢提升"),
         ("序列长度 n", "每头乘法次数", "VQ 的线性复杂度与交叉点")]
for ax, (xl, yl, t) in zip(axes, pairs):
    ax.set_xlabel(xl), ax.set_ylabel(yl), ax.set_title(t)
    ax.grid(alpha=0.3, which="both"), ax.legend()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
    ax.yaxis.set_minor_formatter(NullFormatter())

plt.tight_layout()
plt.savefig("fig_07_05_transformer_vq.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_transformer_vq.png")
