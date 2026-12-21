# -*- coding: utf-8 -*-
"""
ReRoPE：把相对位置"截断"在窗口 w，并用两次 Attention 实现分段线性位置
  - 窗口内步长 1（局部不失真），窗口外位置恒为 w（永不越界）；
  - 代数恒等式：(R_i q)^T (R_j k) = q^T R_{j-i} k；
  - ReRoPE 的第二路是 q^T R_{-w} k，Leaky 的第二路是 q^T R_{(j-i+w)/k-w} k；
  - w 必须不超过训练中出现过的最大相对距离 N-1，否则截断值本身就是 OOD。

参考：苏剑林《Transformer升级之路：12、无限外推的ReRoPE？》
      https://spaces.ac.cn/archives/9708

运行：python ch08_infinite_reroope.py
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

rng = np.random.default_rng(0)
d = 64
idx = np.arange(d // 2)
theta = 10000.0 ** (-2.0 * idx / d)


def rope(x, pos):
    """对最后一维做 RoPE；pos 可以是标量或与 x 行数相同的向量。"""
    v = np.asarray(x).reshape(-1, d // 2, 2)
    ang = np.atleast_1d(pos)[:, None] * theta[None, :]
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(v)
    out[..., 0] = v[..., 0] * c - v[..., 1] * s
    out[..., 1] = v[..., 0] * s + v[..., 1] * c
    return out.reshape(np.shape(x))


q, k = rng.normal(size=d), rng.normal(size=d)
i, j, w, kk = 1000, 700, 128, 8.0
print("=== 代数恒等式核验（d=64, i=%d, j=%d, w=%d）===" % (i, j, w))

e1 = abs(rope(q, i) @ rope(k, j) - q @ rope(k, j - i))
print(f"绝对旋转写法与相对位置写法之差 = {e1:.2e}")

# ReRoPE 第二路
lhs = rope(q, w) @ k
rhs = q @ rope(k, -w)
print(f"ReRoPE 第二路 (R_w q)^T k - q^T R_-w k = {abs(lhs - rhs):.2e}")

# Leaky ReRoPE 第二路
p_i = w + (i - w) / kk
p_j = j / kk
lhs2 = rope(q, p_i) @ rope(k, p_j)
rhs2 = q @ rope(k, (j - i + w) / kk - w)
print(f"Leaky 第二路 q^T R_((j-i+w)/k-w) k 的误差 = {abs(lhs2 - rhs2):.2e}")

# 单步解码：把两次矩阵合成一次
for (ii, jj) in [(200, 150), (200, 20), (200, 60)]:
    a2 = q @ rope(k, max(jj - ii, -w))
    a_ref = q @ rope(k, jj - ii) if ii - jj < w else q @ rope(k, -w)
    print(f"单步解码 i={ii}, j={jj}: 合并式与分段式之差 {abs(a2 - a_ref):.2e}")

# ---------- 截断的覆盖率与 w 的合法范围 ----------
print("\n=== 窗口截断的代价（测试长度 4096）===")
Lt, N = 4096, 512
for ww in (64, 128, 256, 512, 1024):
    clipped = (Lt - ww) * (Lt - ww + 1) / 2 / (Lt * (Lt + 1) / 2)
    ood = "是" if ww > N - 1 else "否"
    print(f"w={ww:>4}: 被截断的 token 对 {clipped * 100:5.1f}%，"
          f"截断值是否超出训练最大距离 {N-1}：{ood}")
print(f"直接外推的最大相对位置 {Lt-1}，ReRoPE(w=128) 恒为 128，"
      f"压缩到 {128/(Lt-1)*100:.1f}%")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

ax = axes[0]
L = 48
w0 = 12
dd = np.minimum(np.subtract.outer(np.arange(L), np.arange(L)), w0)
im = ax.imshow(dd, cmap="viridis", origin="upper")
ax.set_title("ReRoPE 的相对位置矩阵（$L=48,w=12$）")
ax.set_xlabel("key 位置 $j$")
ax.set_ylabel("query 位置 $i$")
plt.colorbar(im, ax=ax, fraction=0.046)

ax = axes[1]
ws = np.array([16, 32, 64, 128, 256, 512, 768, 1024])
frac = (Lt - ws) * (Lt - ws + 1) / 2 / (Lt * (Lt + 1) / 2)
ax.plot(ws, frac * 100, "o-")
ax.axvline(N - 1, color="C3", ls="--", lw=1, label="训练最大距离 $N-1=511$")
ax.set_xlabel("窗口 $w$")
ax.set_ylabel("被截断的 token 对（%）")
ax.set_title("$w$ 越大，越多的对共享同一位置；$w>N-1$ 即越界")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_08_infinite_reroope.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_infinite_reroope.png")
