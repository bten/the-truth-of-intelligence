"""
多模态位置编码的简单思考：从 RoPE-1D 到 RoPE-2D
参考：苏剑林《Transformer升级之路：17、多模态位置编码的简单思考》
      https://spaces.ac.cn/archives/10040

  R_{x,y} = blockdiag(R_x, R_y)，文本取 (n,n) 时退化为 RoPE-1D；
  直接 Flatten 会把二维邻域压成一维，横向/纵向步长分别为 1 和 w；
  RoPE-Tie 对图像坐标乘以 (s,t)，令首 Patch 与末 Patch 到两侧文本的间隔相等：
      (h+1)s = (w+1)t.
  整数解 s=w+1, t=h+1 ⇒ 图像等价于 (w+1)(h+1)-1 个 Token；
  非整数解 s=(wh+1)/(h+1), t=(wh+1)/(w+1) ⇒ 图像恰好等价于 wh 个 Token。

运行：python ch08_multimodal_rope17.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
d, base = 16, 10000.0
theta = base ** (-2 * np.arange(d // 2) / d)


def rope1d(vec, pos):
    v = np.asarray(vec, dtype=float).reshape(d // 2, 2)
    ang = pos * theta
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(v)
    out[:, 0] = v[:, 0] * c - v[:, 1] * s
    out[:, 1] = v[:, 0] * s + v[:, 1] * c
    return out.reshape(-1)


def rope2d(vec, cx, cy):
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


# ---------- 1. RoPE-2D 的块对角结构与兼容性 ----------
q = rng.standard_normal(d)
print("=== 兼容性：R_(n,n) 与 RoPE-1D ===")
for n in (1, 42, 1000):
    print(f"n={n:>4}: max|R_(n,n) q - R_n q| = "
          f"{np.max(np.abs(rope2d(q, n, n) - rope1d(q, n))):.3e}")

# 相对位置：固定 q,k，打分只依赖坐标差
print("\n=== 二维相对位置 ===")
for delta in [(1, 0), (0, 1), (3, 2)]:
    s1 = rope2d(q, 5 + delta[0], 7 + delta[1]) @ rope2d(q * 0.7 + 0.2, 5, 7)
    s2 = rope2d(q, 105 + delta[0], 207 + delta[1]) @ rope2d(q * 0.7 + 0.2, 105, 207)
    print(f"delta={delta}: 两处打分差 = {abs(s1 - s2):.3e}")

# ---------- 2. Flatten 的邻域畸变 ----------
print("\n=== 直接 Flatten 的邻域畸变 ===")
for w in (8, 16, 32):
    print(f"图像宽 w={w:>2}: 横向邻居步长=1, 纵向邻居步长={w}, 比值={w}")

# ---------- 3. RoPE-Tie 整数解 ----------
L, w, h = 10, 6, 4
s, t = w + 1, h + 1
first = (L + s, L + t)
last = (L + h * s, L + w * t)
K = L + (w + 1) * (h + 1)
gap_left = (first[0] - L, first[1] - L)
gap_right = (K - last[0], K - last[1])
print("\n=== RoPE-Tie 整数解 ===")
print(f"s={s}, t={t}, 首 Patch={first}, 末 Patch={last}, K={K}")
print(f"左间隔={gap_left}, 右间隔={gap_right}, 相等={gap_left == gap_right}")
equiv_int = K - L - 1
print(f"图像等价 Token 数 = {equiv_int}, 真实 wh = {w*h}, "
      f"膨胀 = {equiv_int/(w*h)-1:.1%}")
print(f"w=h=16 时: 等价 {17*17-1} 个 Token vs 真实 256, "
      f"膨胀 = {(17*17-1)/256-1:.1%}")

# ---------- 4. RoPE-Tie 非整数解 ----------
s2 = (w * h + 1) / (h + 1)
t2 = (w * h + 1) / (w + 1)
first2 = (L + s2, L + t2)
last2 = (L + h * s2, L + w * t2)
K2 = L + w * h + 1
gap_left2 = (first2[0] - L, first2[1] - L)
gap_right2 = (K2 - last2[0], K2 - last2[1])
print("\n=== RoPE-Tie 非整数解 ===")
print(f"s={s2:.4f}, t={t2:.4f}, 左间隔={gap_left2}, 右间隔={gap_right2}")
print(f"两段文本之间的 Token 数 = {K2 - L - 1} (w*h={w*h})")

# ---------- 5. 不做 scale 的对称性失败 ----------
first3 = (L + 1, L + 1)
last3 = (L + h, L + w)
K3 = L + w * h + 1
print("\n=== 不做 scale、直接用 (L+x, L+y) ===")
print(f"首 Patch={first3}, 末 Patch={last3}, 右文本=({K3},{K3})")
print(f"左间隔=(1,1), 右间隔=({K3-last3[0]},{K3-last3[1]})")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
W0, H0 = 8, 8
ids = np.arange(W0 * H0).reshape(H0, W0)
im = ax.imshow(ids, cmap="viridis")
ax.set_xlabel("patch column")
ax.set_ylabel("patch row")
ax.set_title("Flattening an 8x8 image: row step = 8, column step = 1")
ax.set_xticks(range(W0))
ax.set_yticks(range(H0))
for i in range(H0):
    for j in range(W0):
        ax.text(j, i, str(ids[i, j]), ha="center", va="center",
                color="w", fontsize=7)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = axes[1]
xs = [L + s * y for y in range(w) for x in range(h)]
ys = [L + t * x for y in range(w) for x in range(h)]
ax.scatter(xs, ys, s=28, c="tab:blue", label="image patches")
ax.scatter([L, K], [L, K], s=90, c="tab:red", marker="*",
           label="left / right text")
ax.annotate("", xy=(L + s, L), xytext=(L, L),
            arrowprops=dict(arrowstyle="<->", color="gray"))
ax.annotate("", xy=(K, K), xytext=(last[0], last[1]),
            arrowprops=dict(arrowstyle="<->", color="gray"))
ax.set_xlabel("x position")
ax.set_ylabel("y position")
ax.set_title("RoPE-Tie: both gaps equal to (s, t) = (7, 5)")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_04_multimodal_rope17.png", dpi=150)
print("\n图已保存：fig_07_04_multimodal_rope17.png")
