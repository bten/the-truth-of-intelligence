"""
多模态位置编码（三）：兼容性、等价性与对称性
参考：苏剑林《"闭门造车"之多模态思路浅谈（三）：位置编码》
      https://spaces.ac.cn/archives/10352

  RoPE-2D: R_{x,y} = blockdiag(R_x, R_y)
  兼容性：R_n = R_{n,n}，文本位置取 (n,n) 时退化为 RoPE-1D；
  等价性：w*h 个 Patch 等价于 w*h 个 Token，右段文本从 (L+wh+1) 开始；
  对称性：左文本→首 Patch 的间隔 = 末 Patch→右文本的间隔。
  取 gamma=1 解得
      beta1 = L + (wh - h)/2,   beta2 = L + (wh - w)/2.

运行：python ch08_multimodal_rope3.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
d, base = 16, 10000.0
theta = base ** (-2 * np.arange(d // 2) / d)   # 8 个频率


def rope1d(vec, pos):
    v = np.asarray(vec, dtype=float).reshape(d // 2, 2)
    ang = pos * theta
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(v)
    out[:, 0] = v[:, 0] * c - v[:, 1] * s
    out[:, 1] = v[:, 0] * s + v[:, 1] * c
    return out.reshape(-1)


def rope2d(vec, cx, cy):
    """前一半维度用 x 旋转，后一半维度用 y 旋转。"""
    v = np.asarray(vec, dtype=float).reshape(d // 2, 2)
    half = d // 4
    out = np.empty_like(v)
    for lo, coord in ((0, cx), (half, cy)):
        ang = coord * theta[lo:lo + half]
        c, s = np.cos(ang), np.sin(ang)
        seg = v[lo:lo + half]
        out[lo:lo + half, 0] = seg[:, 0] * c - seg[:, 1] * s
        out[lo:lo + half, 1] = seg[:, 0] * s + seg[:, 1] * c
    return out.reshape(-1)


# ---------- 1. 兼容性：R_{n,n} == RoPE-1D ----------
q = rng.standard_normal(d)
print("=== 兼容性：R_(n,n) 与 RoPE-1D 的差异 ===")
for n in (1, 7, 1000):
    diff = np.max(np.abs(rope2d(q, n, n) - rope1d(q, n)))
    print(f"n={n:>4}: max|R_(n,n) q - R_n q| = {diff:.3e}")

# ---------- 2. 图像内的相对位置性质 ----------
w, h = 4, 4
coords = [(x, y) for x in range(1, h + 1) for y in range(1, w + 1)]
Q = rng.standard_normal((len(coords), d))
K = rng.standard_normal((len(coords), d))


def score_matrix(shift):
    Rq = np.array([rope2d(Q[p], coords[p][0] + shift[0], coords[p][1] + shift[1])
                   for p in range(len(coords))])
    Rk = np.array([rope2d(K[r], coords[r][0] + shift[0], coords[r][1] + shift[1])
                   for r in range(len(coords))])
    return Rq @ Rk.T


S0 = score_matrix((0, 0))
S1 = score_matrix((13, 29))
print("\n=== 图像位置整体平移后的打分变化 ===")
print(f"max|S(shift) - S(0)| = {np.max(np.abs(S1 - S0)):.3e}")
print(f"打分动态范围 = {np.max(np.abs(S0)):.3f}")

# 固定同一个 q,k，打分只应依赖坐标差 (dx,dy)
qv, kv = rng.standard_normal(d), rng.standard_normal(d)
groups = {}
for x0 in range(0, 5):
    for y0 in range(0, 5):
        for dx, dy in [(1, 0), (0, 1), (2, 3), (3, 1)]:
            s = rope2d(qv, x0 + dx, y0 + dy) @ rope2d(kv, x0, y0)
            groups.setdefault((dx, dy), []).append(s)
spread = max(np.std(v) for v in groups.values())
print(f"同一 (q,k) 下固定 (dx,dy) 时打分的最大标准差 = {spread:.3e}")

# ---------- 3. 对称性 + 等价性：求解 beta ----------
L, w, h = 10, 6, 4
beta1 = L + (w * h - h) / 2
beta2 = L + (w * h - w) / 2
first = (beta1 + 1, beta2 + 1)
last = (beta1 + h, beta2 + w)
K = L + w * h + 1
gap_left = (first[0] - L, first[1] - L)
gap_right = (K - last[0], K - last[1])
print("\n=== 对称性与等价性 ===")
print(f"beta1={beta1}, beta2={beta2}, 首 Patch={first}, 末 Patch={last}")
print(f"左文本→首 Patch 间隔 = {gap_left}")
print(f"末 Patch→右文本 间隔 = {gap_right}")
print(f"两段文本之间的 Token 数 = {K - L - 1} (w*h={w*h})")

# 旧版 RoPE-Tie 的 Patch 间隔随图像高度变化
print("\n=== Patch 间隔是否依赖图像尺寸 ===")
for hh in (4, 2):
    print(f"高 h={hh}: 旧方案垂直间隔 = h+1 = {hh + 1}, 新方案 = 1")

# ---------- 4. 三维推广 ----------
w3, h3, t3 = 6, 4, 3
W = w3 * h3 * t3
beta3 = [L + (W - h3) / 2, L + (W - w3) / 2, L + (W - t3) / 2]
first3 = [b + 1 for b in beta3]
last3 = [beta3[0] + h3, beta3[1] + w3, beta3[2] + t3]
K3 = L + W + 1
gapL3 = [f - L for f in first3]
gapR3 = [K3 - x for x in last3]
print("\n=== 三维（文本-视频）对称性 ===")
print(f"beta = {beta3}")
print(f"左间隔 = {gapL3}")
print(f"右间隔 = {gapR3}")

# M-RoPE：beta=L，gamma=1，右侧文本取最大坐标+1
first_m = [L + 1, L + 1, L + 1]
last_m = [L + h3, L + w3, L + t3]
K_m = L + max(h3, w3, t3) + 1
gapL_m = [f - L for f in first_m]
gapR_m = [K_m - x for x in last_m]
print("M-RoPE: 左间隔 =", gapL_m, " 右间隔 =", gapR_m)

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
labels = ["old, h=4", "old, h=2", "new, h=4", "new, h=2"]
vals = [5, 3, 1, 1]
bars = ax.bar(labels, vals, color=["tab:red", "tab:orange", "tab:blue", "tab:green"])
ax.set_ylabel("vertical patch spacing")
ax.set_title("Old RoPE-Tie spacing depends on image height")
ax.grid(alpha=0.3, axis="y")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.08, str(v), ha="center")

ax = axes[1]
x = np.arange(3)
mismatch_tv = [abs(a - b) for a, b in zip(gapL3, gapR3)]
mismatch_m = [abs(a - b) for a, b in zip(gapL_m, gapR_m)]
ax.bar(x - 0.18, mismatch_tv, 0.36, label="RoPE-TV (new)", color="tab:green")
ax.bar(x + 0.18, mismatch_m, 0.36, label="M-RoPE", color="tab:red")
ax.set_xticks(x)
ax.set_xticklabels(["x axis", "y axis", "z axis"])
ax.set_ylabel("|left gap - right gap|")
ax.set_title("Symmetry error in the 3D text-video layout")
ax.legend()
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_04_multimodal_rope3.png", dpi=150)
print("\n图已保存：fig_07_04_multimodal_rope3.png")
