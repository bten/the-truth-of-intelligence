# -*- coding: utf-8 -*-
"""
从 EMD 到 WMD 再到 WRD：词移距离及其两个下界
（苏剑林《从EMD、WMD到WRD：文本向量序列的相似度计算》 https://spaces.ac.cn/archives/7388）

WMD 把两个句子看成两堆"词向量上的土"，用最优传输（推土机距离）计算
把一句推成另一句的最小代价：

    WMD = min_{γ>=0} Σ γ_ij ||w_i - w'_j||
          s.t. Σ_j γ_ij = 1/n,  Σ_i γ_ij = 1/n'

对任意可行 γ，由三角不等式立刻得到 Word Centroid Distance：

    Σγ_ij||w_i-w'_j|| >= ||Σ_i(Σ_j γ_ij) w_i - Σ_j(Σ_i γ_ij) w'_j||
                      = ||mean(w) - mean(w')||.

WRD 把模长当权重、把欧氏距离换成余弦距离，于是代价落在 [0,2]，
并有 2·WRD >= ||Σw_i/Z - Σw'_j/Z'||²（Z=Σ||w_i||）。

本脚本用熵正则 Sinkhorn 解最优传输（数值稳定、无需 scipy），验证
两个下界、WRD 的 [0,2] 值域，以及用 WCD 剪枝的召回率。

运行：python ch03_word_mover_distance.py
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

rng = np.random.default_rng(7388)
out_dir = os.path.dirname(os.path.abspath(__file__))

D = 16
N_WORD = 40
N_CLUSTER = 4

centers = rng.normal(size=(N_CLUSTER, D))
centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 3.0
cluster = rng.integers(0, N_CLUSTER, size=N_WORD)
words = centers[cluster] + 0.6 * rng.normal(size=(N_WORD, D))
word_norm = np.linalg.norm(words, axis=1, keepdims=True)


def make_sentence(n):
    """长度 n 的句子：词从 40 个词里随机抽（可重复）"""
    return words[rng.integers(0, N_WORD, size=n)]


def sinkhorn(p, q, C, eps=0.05, iters=2000, tol=1e-8):
    """熵正则最优传输，返回 (运输代价, 传输方案)"""
    K = np.exp(-C / eps)
    u = np.ones_like(p)
    v = np.ones_like(q)
    for _ in range(iters):
        u = p / (K @ v + 1e-300)
        v = q / (K.T @ u + 1e-300)
        err = max(np.max(np.abs(u * (K @ v) - p)),
                  np.max(np.abs(v * (K.T @ u) - q)))
        if err < tol:
            break
    gamma = u[:, None] * K * v[None, :]
    return float((gamma * C).sum()), gamma


def wmd(x, y, eps=0.05):
    n, m = len(x), len(y)
    C = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2)
    cost, gam = sinkhorn(np.full(n, 1.0 / n), np.full(m, 1.0 / m), C, eps)
    return cost, gam


def wrd(x, y, eps=0.05):
    nx = np.linalg.norm(x, axis=1)
    ny = np.linalg.norm(y, axis=1)
    p, q = nx / nx.sum(), ny / ny.sum()
    cos = (x / nx[:, None]) @ (y / ny[:, None]).T
    C = 1.0 - cos
    cost, gam = sinkhorn(p, q, C, eps)
    return cost, gam


# ----------------------------------------------------------------------
# 实验一：WMD 与 WCD 下界
# ----------------------------------------------------------------------
n_pairs = 120
wmd_vals, wcd_vals, marg_err = [], [], []
for _ in range(n_pairs):
    x = make_sentence(rng.integers(5, 10))
    y = make_sentence(rng.integers(5, 10))
    cost, gam = wmd(x, y)
    wmd_vals.append(cost)
    wcd_vals.append(np.linalg.norm(x.mean(0) - y.mean(0)))
    marg_err.append(max(np.max(np.abs(gam.sum(1) - 1.0 / len(x))),
                        np.max(np.abs(gam.sum(0) - 1.0 / len(y)))))
wmd_vals, wcd_vals = np.array(wmd_vals), np.array(wcd_vals)
viol = int(np.sum(wmd_vals < wcd_vals - 1e-9))
ratio = wmd_vals / np.maximum(wcd_vals, 1e-12)

# 同一句子对自身
self_cost, _ = wmd(np.asarray([words[0], words[1]]), np.asarray([words[0], words[1]]))

# ----------------------------------------------------------------------
# 实验二：WRD、值域与旋转下界
# ----------------------------------------------------------------------
wrd_vals, wrd_bound = [], []
for _ in range(n_pairs):
    x = make_sentence(rng.integers(5, 10))
    y = make_sentence(rng.integers(5, 10))
    c, _ = wrd(x, y, eps=0.05)
    wrd_vals.append(c)
    bx = x.sum(0) / np.linalg.norm(x, axis=1).sum()
    by = y.sum(0) / np.linalg.norm(y, axis=1).sum()
    wrd_bound.append(np.linalg.norm(bx - by) ** 2)
wrd_vals, wrd_bound = np.array(wrd_vals), np.array(wrd_bound)
viol_w = int(np.sum(2 * wrd_vals < wrd_bound - 1e-9))

# ----------------------------------------------------------------------
# 实验三：Sinkhorn 的 ε 收敛
# ----------------------------------------------------------------------
xa, ya = make_sentence(6), make_sentence(6)
epss = np.array([0.2, 0.1, 0.05, 0.02, 0.01])
curve = np.array([wmd(xa, ya, eps=e)[0] for e in epss])

# 反向句：WRD 能取到上界 2
v = words[0]
w_antipodal, _ = wrd(np.asarray([v, v]), np.asarray([-v, -v]))

# ----------------------------------------------------------------------
# 实验四：用 WCD 剪枝检索
# ----------------------------------------------------------------------
query = make_sentence(6)
cands = [make_sentence(rng.integers(5, 10)) for _ in range(150)]
wmd_c = np.array([wmd(query, c)[0] for c in cands])
wcd_c = np.array([np.linalg.norm(query.mean(0) - c.mean(0)) for c in cands])
top10 = np.argsort(wmd_c)[:10]
kept_fracs = [0.1, 0.2, 0.3, 0.5]
recalls = []
for f in kept_fracs:
    keep = np.argsort(wcd_c)[:int(len(cands) * f)]
    recalls.append(len(set(keep) & set(top10)) / 10.0)

print("=== 词移距离与下界（Sinkhorn 熵正则 OT）===")
print("OT 边缘约束最大误差 %.2e" % max(marg_err))
print("WMD >= WCD 违反次数 %d / %d" % (viol, n_pairs))
print("WMD/WCD 平均 %.4f，最小 %.4f，最大 %.4f" % (ratio.mean(), ratio.min(), ratio.max()))
print("同一句子对自身 WMD = %.3e" % self_cost)
print("WRD 随机句对最大值 %.4f，反向句 WRD = %.4f（上界 2）"
      % (wrd_vals.max(), w_antipodal))
print("2*WRD >= 旋转下界 违反 %d 次" % viol_w)
print("旋转下界 / (2*WRD) 平均 %.4f" % (wrd_bound / (2 * wrd_vals + 1e-12)).mean())
print("WMD 随 eps=0.2/0.1/0.05/0.02/0.01："
      + " / ".join("%.6f" % v for v in curve))
print("eps 从 0.02 到 0.01 的相对变化 %.2e" % (abs(curve[-1] - curve[-2]) / float(curve[-2])))
print("WCD 剪枝保留比例 0.1/0.2/0.3/0.5 时 WMD top-10 召回："
      + " / ".join("%.2f" % r for r in recalls))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

ax = axes[0]
ax.scatter(wcd_vals, wmd_vals, s=12, alpha=0.6, color="#2b6cb0")
lim = [0, max(wmd_vals.max(), wcd_vals.max()) * 1.05]
ax.plot(lim, lim, "k--", lw=1.2, label="$y=x$（下界）")
ax.set_xlabel("WCD $=\\|\\bar w-\\bar w'\\|$")
ax.set_ylabel("WMD")
ax.set_title("所有点都在 $y=x$ 上方：WCD 是硬下界")
ax.legend(fontsize=9); ax.grid(alpha=0.25)

ax = axes[1]
ax.hist(ratio, bins=40, color="#2f855a", alpha=0.8)
ax.set_xlabel("WMD / WCD"); ax.set_ylabel("频数")
ax.set_title("下界的松弛比集中在 $%.1f$ 倍附近" % np.median(ratio))
ax.grid(alpha=0.25)

ax = axes[2]
ax.semilogx(epss, curve, "o-", color="#c53030")
ax.set_xticks(epss)
ax.set_xticklabels(["%.2f" % e for e in epss])
ax.minorticks_off()
ax.axhline(curve[-1], color="k", ls=":", lw=1.0)
ax.set_xlabel("熵正则系数 $\\epsilon$（对数轴）"); ax.set_ylabel("WMD 的 OT 代价")
ax.set_title("$\\epsilon\\to0$ 时收敛到精确 EMD")
ax.grid(alpha=0.25, which="both")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_03_word_mover_distance.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("图已保存：fig_07_03_word_mover_distance.png")
