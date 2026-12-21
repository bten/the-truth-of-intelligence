# -*- coding: utf-8 -*-
"""
二维 RoPE：把行、列分别旋转，得到 R_{x,y} = blockdiag(R_x, R_y)。

  - 相对性：R_{x1,y1}^T R_{x2,y2} = R_{x2-x1, y2-y1}；
  - 可逆性：由 R_{x,y} 可反解出 (x, y)；
  - 可分性：打分 q^T R_{dx,dy} k = a(dx) + b(dy)，两个方向互不干扰；
  - 对比：把二维位置展平成一维（index = x*h + y），
          (x+1,y) 与 (x,y+1) 到 (x,y) 的“距离”变成 h 与 1，方向信息失真。

参考：苏剑林《Transformer升级之路：4、二维位置的旋转式位置编码》
      https://spaces.ac.cn/archives/8397

运行：python ch08_rope_2d.py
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
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(1)

d = 8
half = d // 2                       # 前一半给行坐标 x，后一半给列坐标 y
theta = 10000.0 ** (-2.0 * np.arange(half // 2) / d)   # 每个块一个角速度


def rope_1d(vec, p):
    """一维 RoPE：把 vec（长度 half，偶数）按 p*theta_i 分块旋转。"""
    out = vec.copy()
    for i, t in enumerate(theta):
        a, b = 2 * i, 2 * i + 1
        c, s = np.cos(p * t), np.sin(p * t)
        out[a] = c * vec[a] - s * vec[b]
        out[b] = s * vec[a] + c * vec[b]
    return out


def rope_2d(vec, x, y):
    """二维 RoPE：行、列各施加一次一维 RoPE。"""
    out = np.empty_like(vec)
    out[:half] = rope_1d(vec[:half], x)
    out[half:] = rope_1d(vec[half:], y)
    return out


def R2(x, y):
    """二维 RoPE 的矩阵形式 R_{x,y}（作用在 d 维列向量上）。"""
    M = np.zeros((d, d))
    for i, t in enumerate(theta):
        a, b = 2 * i, 2 * i + 1
        c, s = np.cos(x * t), np.sin(x * t)
        M[a, a], M[a, b] = c, -s
        M[b, a], M[b, b] = s, c
    for i, t in enumerate(theta):
        a, b = half + 2 * i, half + 2 * i + 1
        c, s = np.cos(y * t), np.sin(y * t)
        M[a, a], M[a, b] = c, -s
        M[b, a], M[b, b] = s, c
    return M


# ---------- 1. 相对性与正交性 ----------
err_rel, err_orth = 0.0, 0.0
for _ in range(50):
    x1, y1 = rng.integers(-8, 9, size=2)
    x2, y2 = rng.integers(-8, 9, size=2)
    lhs = R2(x1, y1).T @ R2(x2, y2)
    err_rel = max(err_rel, np.linalg.norm(lhs - R2(x2 - x1, y2 - y1)))
    err_orth = max(err_orth, np.linalg.norm(R2(x2, y2).T @ R2(x2, y2) - np.eye(d)))

# ---------- 2. 可分性 ----------
q, k = rng.normal(size=d), rng.normal(size=d)
err_sep = 0.0
for dx in range(-6, 7):
    for dy in range(-6, 7):
        total = q @ R2(dx, dy) @ k
        a = q[:half] @ rope_1d(k[:half], dx)      # 只依赖 dx
        b = q[half:] @ rope_1d(k[half:], dy)     # 只依赖 dy
        err_sep = max(err_sep, abs(total - (a + b)))

# ---------- 3. 展平成一维的代价 ----------
h = 8
print("=== 二维位置：展平 vs 二维 RoPE ===")
print(f"h x h 网格，展平下标 = x*h + y：")
print(f"  向右移一步 (x+1,y) 的下标差 = {h}，向下移一步 (x,y+1) 的下标差 = 1，比值 {h}:1")
print(f"  二维 RoPE 下两者同为一步：旋转量均为 theta_0 = {theta[0]:.4f}")

print("\n=== 数值核验 ===")
print(f"相对性 max||R_(x1,y1)^T R_(x2,y2) - R_(x2-x1,y2-y1)|| = {err_rel:.2e}")
print(f"正交性 max||R^T R - I|| = {err_orth:.2e}")
print(f"可分性 max|q^T R_(dx,dy) k - [a(dx)+b(dy)]| = {err_sep:.2e}")

# ---------- 作图 ----------
fig = plt.figure(figsize=(15, 4.5))

ax = fig.add_subplot(1, 3, 1)
ax.bar([0, 1], [h, 1], color="tab:red", alpha=0.75, width=0.45, label="展平为一维")
ax.bar([0.5, 1.5], [1, 1], color="tab:blue", alpha=0.75, width=0.45, label="二维 RoPE")
ax.set_xticks([0.25, 1.25])
ax.set_xticklabels(["(x+1, y)\n向右一步", "(x, y+1)\n向下一步"])
ax.set_ylabel("相对距离（以旋转相位计）")
ax.set_title(f"(a) 展平把等距的两步变成 {h}:1")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis="y")

ax = fig.add_subplot(1, 3, 2)
dxs = np.arange(-8, 9)
for dy in [0, 1, 2, 4]:
    ax.plot(dxs, [q @ R2(dx, dy) @ k for dx in dxs], "o-", ms=3,
            label=f"dy = {dy}")
ax.set_xlabel("行偏移 dx")
ax.set_ylabel("打分 q^T R_(dx,dy) k")
ax.set_title("(b) 可分性：不同 dy 的曲线只是竖向平移")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = fig.add_subplot(1, 3, 3)
dxs = np.arange(-8, 9)
a_vals = np.array([q[:half] @ rope_1d(k[:half], dx) for dx in dxs])
b_vals = np.array([q[half:] @ rope_1d(k[half:], dy) for dy in dxs])
ax.plot(dxs, a_vals, "o-", ms=3, label="a(dx)：行方向贡献")
ax.plot(dxs, b_vals, "s--", ms=3, label="b(dy)：列方向贡献")
ax.set_xlabel("偏移量（行或列）")
ax.set_ylabel("打分分量")
ax.set_title(f"(c) 打分 = a(dx) + b(dy)，可分性误差 {err_sep:.0e}")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_08_rope_2d.png", dpi=150, bbox_inches="tight")
print("图已保存：fig_07_08_rope_2d.png")
