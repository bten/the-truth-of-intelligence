# -*- coding: utf-8 -*-
"""非方阵的"行列式"为什么是 sqrt(det(B^T B))——线性映射的体积。

对应小节：4.13 前沿进展：非方阵的"行列式"——线性映射的体积与伪行列式

n x k (n>k) 矩阵 B 的 k 个列向量张成一个 k 维平行体，其 k 维体积是
    |det B| := sqrt(det(B^T B)) = sigma_1 ... sigma_k，
即全部奇异值之积（伪行列式）。QR 分解 B=QR 把正交变换（不改体积）
与上三角 R 分开，立刻得到 |det B|=|det R|。n<k 时改用
sqrt(det(B B^T))，它给出同一组非零奇异值之积；而 sqrt(det(B^T B))=0，
因为 k 个 n 维向量必然线性相关。

运行：python ch04_non_square_det.py
"""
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

rng = np.random.default_rng(20181016)

def gram_volume(B):
    return float(np.sqrt(abs(np.linalg.det(B.T @ B))))

# ---------------- 1. 一般 n x k ----------------
rows = []
for n, k in [(5, 2), (5, 3), (8, 3), (6, 5)]:
    B = rng.normal(size=(n, k))
    vol = gram_volume(B)
    sv = np.linalg.svd(B, compute_uv=False)
    sv_prod = float(np.prod(sv))
    Q, R = np.linalg.qr(B, mode="reduced")
    qr_vol = abs(float(np.linalg.det(R)))
    rows.append((n, k, vol, sv_prod, qr_vol,
                 abs(vol - sv_prod) / sv_prod, abs(vol - qr_vol) / qr_vol))

# ---------------- 2. 低维几何对照 ----------------
# k=1：1 维体积就是模长
b = rng.normal(size=7)
vol1 = gram_volume(b[:, None])
norm1 = float(np.linalg.norm(b))

# n=3,k=2：面积 = 叉积模长
X = rng.normal(size=(3, 2))
area = gram_volume(X)
cross = float(np.linalg.norm(np.cross(X[:, 0], X[:, 1])))
gram2 = float(np.sqrt(np.dot(X[:, 0], X[:, 0]) * np.dot(X[:, 1], X[:, 1])
                      - np.dot(X[:, 0], X[:, 1]) ** 2))

# 方阵：与 |det| 完全一致
S = rng.normal(size=(4, 4))
sq_vol = gram_volume(S)
sq_det = abs(float(np.linalg.det(S)))

# n<k：用 BB^T，非零奇异值之积
W = rng.normal(size=(2, 3))
vol_bbt = float(np.sqrt(abs(np.linalg.det(W @ W.T))))
vol_btb = float(np.sqrt(abs(np.linalg.det(W.T @ W))))
sv_w = np.linalg.svd(W, compute_uv=False)
sv_w_prod = float(np.prod(sv_w))

# 秩亏：两列共线
Z = rng.normal(size=(3, 1)) @ np.array([[1.0, -2.0]])
rank_vol = gram_volume(Z)

# ---------------- 3. 正交不变与列缩放 ----------------
B = rng.normal(size=(6, 3))
Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
vol_b = gram_volume(B)
vol_qb = gram_volume(Q @ B)
orth_err = abs(vol_qb - vol_b) / vol_b
c = 2.5
B_scaled = B.copy()
B_scaled[:, 0] *= c
scale_ratio = gram_volume(B_scaled) / vol_b

print("=== 一般 n x k：三种算法 ===")
for n, k, vol, svp, qrv, e1, e2 in rows:
    print("n=%d,k=%d：sqrt(det(B^T B))=%.6f，奇异值积=%.6f（差 %.2e），|det R|=%.6f（差 %.2e）"
          % (n, k, vol, svp, e1, qrv, e2))
print("=== 低维几何 ===")
print("k=1：体积 %.6f，模长 %.6f，相对差 %.2e" % (vol1, norm1, abs(vol1 - norm1) / norm1))
print("n=3,k=2：Gram 面积 %.6f，叉积模长 %.6f，相对差 %.2e"
      % (area, cross, abs(area - cross) / cross))
print("Gram 行列式开方 %.6f（与面积差 %.2e）" % (gram2, abs(gram2 - area) / area))
print("n=k=4：sqrt(det(B^T B))=%.6f，|det B|=%.6f，相对差 %.2e"
      % (sq_vol, sq_det, abs(sq_vol - sq_det) / sq_det))
print("=== n<k：两个 Gram 矩阵 ===")
print("sqrt(det(B B^T))=%.6f，非零奇异值积=%.6f（相对差 %.2e）"
      % (vol_bbt, sv_w_prod, abs(vol_bbt - sv_w_prod) / sv_w_prod))
print("sqrt(det(B^T B))=%.3e（秩亏，故为 0）" % vol_btb)
print("=== 秩亏与不变性 ===")
print("共线两列：体积 %.3e" % rank_vol)
print("正交变换后体积相对变化 %.2e；单列乘 %.1f 后体积比 %.6f"
      % (orth_err, c, scale_ratio))

# ---------------- 4. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
labels = ["5x2", "5x3", "8x3", "6x5"]
sv_err = [r[5] for r in rows]
qr_err = [r[6] for r in rows]
xx = np.arange(len(labels))
ax.bar(xx - 0.18, np.maximum(sv_err, 1e-18), width=0.36, label="奇异值积")
ax.bar(xx + 0.18, np.maximum(qr_err, 1e-18), width=0.36, label="QR 的 $|\\det R|$")
ax.set_yscale("log")
ax.set_xticks(xx)
ax.set_xticklabels(labels)
ax.set_ylabel("与 $\\sqrt{\\det(B^T B)}$ 的相对误差")
ax.set_title("三种体积算法的一致性")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.scatter([0, 1], [0, 0], s=10)
# 画 3x2 的两列向量与平行四边形
o = np.array([0.0, 0.0])
u, v = X[:2, 0], X[:2, 1]
ax.arrow(0, 0, u[0], u[1], head_width=0.08, color="#4c72b0", length_includes_head=True)
ax.arrow(0, 0, v[0], v[1], head_width=0.08, color="#dd8452", length_includes_head=True)
ax.plot([u[0], u[0] + v[0], v[0]], [u[1], u[1] + v[1], v[1]], "k--", lw=1.0)
ax.text(0.1, 0.1, "面积 = $\\sqrt{\\det(B^T B)}$", fontsize=9)
ax.set_aspect("equal")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_title("$n=3,k=2$：两列张成的平行四边形")
ax.grid(alpha=0.3)

ax = axes[2]
sv_all = np.sort(np.linalg.svd(rng.normal(size=(5, 3)), compute_uv=False))
ax.plot(np.arange(1, 4), sv_all, "o-")
ax.fill_between(np.arange(1, 4), 1.0, sv_all, alpha=0.2, color="#55a868")
ax.set_xlabel("奇异值序号")
ax.set_ylabel("$\\sigma_i$")
ax.set_title("体积 = 全部 $\\sigma_i$ 之积")
ax.grid(alpha=0.3)

from matplotlib.ticker import FuncFormatter
for ax in axes:
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))

plt.tight_layout()
plt.savefig("fig_00_04_non_square_det.png", dpi=150)
print("图已保存：fig_00_04_non_square_det.png")
