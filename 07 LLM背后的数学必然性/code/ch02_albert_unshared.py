# -*- coding: utf-8 -*-
"""
ALBERT 的参数共享 = 对深度的谱范数约束
（苏剑林《抛开约束，增强模型：一行代码提升albert表现》 https://spaces.ac.cn/archives/7187）

ALBERT 令所有层共用一个块：
    h_{l+1} = f(h_l),   l=1..L  ⇒  h_L = f^L(h_0).
在不动点附近，雅可比是 J_f^L，奇异值是 σ_i(J_f)^L。于是共享把"深度"
变成了同一条映射的迭代次数，并强制整条网络的 Lipschitz 常数只能是
λ^L（λ 为共享块的谱范数）：

    要保持 12 层后模长既不消失也不爆炸，必须有 λ^L ∈ [0.5, 2]，
    即 λ ∈ [0.944, 1.059]——每层只有 ±5.8% 的窗口。

未共享时，雅可比是 ∏_l J_l，约束只落在 12 个谱范数的乘积上，每层
可以偏离 1 得多得多；函数类也从对角子流形 { (W,...,W) } 扩张到整个
乘积流形。代价是参数量从 P 变成 L·P（base 版 7.08M → 84.93M）。

本脚本验证：共享幂次的模长窗口、条件数的指数放大、以及参数账本。

运行：python ch02_albert_unshared.py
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

rng = np.random.default_rng(7187)
out_dir = os.path.dirname(os.path.abspath(__file__))

d, L = 64, 12
x = rng.normal(size=d)
x /= np.linalg.norm(x)


def random_map(smax, smin):
    """构造谱范数受控的随机方阵。"""
    U, _ = np.linalg.qr(rng.normal(size=(d, d)))
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    s = np.geomspace(smin, smax, d)
    return U @ np.diag(s) @ V.T


print("=== 共享块：深度就是谱范数的幂次 ===")
window = []
for lam in [0.90, 0.95, 1.00, 1.05, 1.10]:
    W = random_map(lam, lam)
    ratio = np.linalg.norm(np.linalg.matrix_power(W, L) @ x)
    window.append(ratio)
    print("λ=%.2f：12 层后 ||W^12 x||/||x|| = %.6f（λ^12=%.6f）"
          % (lam, ratio, lam ** L))

lo, hi = 0.5 ** (1 / L), 2.0 ** (1 / L)
print("保持模长在 [0.5,2] 的共享谱范数窗口：[%.6f, %.6f]，宽度 %.2f%%"
      % (lo, hi, 100 * (hi - lo)))

# 条件数：共享把每层各向异性放大成 κ^L
print("\n=== 条件数：共享是指数放大，未共享可以逐层抵消 ===")
for l in [1, 2, 4, 8, 12]:
    Ws = random_map(1.10, 0.90)
    kap = np.linalg.cond(Ws)
    P = np.eye(d)
    for _ in range(l):
        P = random_map(1.10, 0.90) @ P
    print("L=%2d：共享 κ^L=%.3e，未共享乘积 κ=%.3e"
          % (l, kap ** l, np.linalg.cond(P)))

# 参数账本（与 2.16 相同的 base 配置）
P_block = 7.08e6
print("\n=== 参数账本 ===")
print("共享：%.2fM；未共享：%.2fM；倍数 %.2f"
      % (P_block / 1e6, L * P_block / 1e6, L))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
ls = np.arange(1, 13)
for lam, c in zip([0.90, 0.95, 1.00, 1.05, 1.10],
                  ["#2b6cb0", "#38a169", "#4a5568", "#dd6b20", "#c53030"]):
    ax.plot(ls, lam ** ls, "o-", ms=3, color=c, label="λ=%.2f" % lam)
ax.axhspan(0.5, 2.0, color="gray", alpha=0.12)
ax.set_xlabel("共享层数 $L$")
ax.set_ylabel("$\\lambda^L$")
ax.set_title("共享把深度变成谱范数的幂")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
ls_all = np.arange(1, 13)
kap = np.linalg.cond(random_map(1.10, 0.90))
shared_k = kap ** ls_all
unshared_k = []
for l in ls_all:
    P = np.eye(d)
    for _ in range(l):
        P = random_map(1.10, 0.90) @ P
    unshared_k.append(np.linalg.cond(P))
ax.semilogy(ls_all, shared_k, "o-", ms=3, color="#2b6cb0", label="共享 $\\kappa^L$")
ax.semilogy(ls_all, unshared_k, "s-", ms=3, color="#c53030",
            label="未共享 $\\prod W_l$ 的 $\\kappa$")
ax.set_xlabel("层数 $L$")
ax.set_ylabel("条件数")
ax.set_title("共享把各向异性变成指数")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

ax = axes[2]
sv_shared = np.linalg.svd(np.linalg.matrix_power(random_map(1.05, 0.95), 12),
                          compute_uv=False)
Pm = np.eye(d)
for _ in range(12):
    Pm = random_map(1.05, 0.95) @ Pm
sv_unshared = np.linalg.svd(Pm, compute_uv=False)
ax.semilogy(sv_shared, "o-", ms=3, color="#2b6cb0", label="共享 $W^{12}$")
ax.semilogy(sv_unshared, "s-", ms=3, color="#c53030", label="未共享 $\\prod W_l$")
ax.set_xlabel("奇异值序号")
ax.set_ylabel("奇异值")
ax.set_title("12 层后的奇异值谱")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_02_albert_unshared.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_albert_unshared.png")
