# -*- coding: utf-8 -*-
"""
RoPE + Bias = 更好的长度外推：Q/K 的 Bias 经过旋转后变成"衰减的相对位置偏置"
  - (q+a)^T R_m^T R_n (k+b) 展开为四项；
  - 第四项 a^T R_{n-m} b 在 a=b 取特定形式时随 |n-m| 衰减，起局部化作用；
  - 第二、三项是固定向量与各向同性向量的内积，期望为 0，效应较弱；
  - 没有 RoPE 时 Q/K 的 Bias 会被 softmax 约掉，有 RoPE 时约不掉。

参考：苏剑林《Bias项的神奇作用：RoPE + Bias = 更好的长度外推性》
      https://spaces.ac.cn/archives/9577

运行：python ch08_rope_bias.py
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


def rot(x, pos):
    v = np.asarray(x, dtype=float).reshape(*np.shape(x)[:-1], d // 2, 2)
    ang = np.atleast_1d(pos)[..., None] * theta
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(v)
    out[..., 0] = v[..., 0] * c - v[..., 1] * s
    out[..., 1] = v[..., 0] * s + v[..., 1] * c
    return out.reshape(np.shape(x))


# 与 Sandwich 等价的 Bias 形式：每个二维块取 (sqrt(lambda), 0)
lam = 1.0
ab = np.zeros(d)
ab[0::2] = np.sqrt(lam)

print("=== 第四项 a^T R_d b 随距离的衰减 ===")
for dist in (0, 1, 8, 32, 128, 512, 1024):
    val = ab @ rot(ab, dist)
    print(f"|m-n|={dist:>5}: a^T R_d b = {val:>8.3f}")

# ---------- 第二、三项的期望 ----------
print("\n=== 第二、三项的统计（随机各向同性 q,k, 100000 次）===")
M = 100000
Q = rng.normal(size=(M, d))
K = rng.normal(size=(M, d))
dist = 64
t2 = np.einsum("id,id->i", ab[None, :].repeat(M, 0), rot(K, dist))
t3 = np.einsum("id,id->i", Q, rot(ab, dist)[None, :].repeat(M, 0))
t1 = np.einsum("id,id->i", Q, rot(K, dist))
print(f"|term2| 均值 {t2.mean():>8.3f}，std {t2.std():>7.3f}")
print(f"|term3| 均值 {t3.mean():>8.3f}，std {t3.std():>7.3f}")
print(f"|term1| 均值 {t1.mean():>8.3f}，std {t1.std():>7.3f}")
print(f"|term4| 是确定值 {ab @ rot(ab, dist):.3f}，是四项中的主导项，"
      "整体随距离下降（叠加振荡）")

# ---------- softmax 能否约掉 Bias ----------
print("\n=== 无 RoPE 时 Bias 被约掉，有 RoPE 时约不掉 ===")
n = 256
q = rng.normal(size=d)
kk = rng.normal(size=(n, d))
b = rng.normal(size=d) * 0.5
s0 = kk @ q
s1 = (kk + b) @ q
p0 = np.exp(s0 - s0.max())
p0 /= p0.sum()
p1 = np.exp(s1 - s1.max())
p1 /= p1.sum()
print(f"无 RoPE：加 Bias 前后注意力分布的最大差 {np.abs(p0 - p1).max():.2e}")

m = n - 1
s2 = rot(kk, np.arange(n)) @ rot(q, m)
s3 = rot(kk + b, np.arange(n)) @ rot(q, m)
q2 = np.exp(s2 - s2.max())
q2 /= q2.sum()
q3 = np.exp(s3 - s3.max())
q3 /= q3.sum()
print(f"有 RoPE：加 Bias 前后注意力分布的最大差 {np.abs(q2 - q3).max():.3f}")
print(f"有 RoPE 时 Bias 带来的打分变化范围 "
      f"[{(s3 - s2).min():.2f}, {(s3 - s2).max():.2f}]，随位置变化")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ds = np.arange(0, 1025)
ax.plot(ds, [ab @ rot(ab, t) for t in ds], lw=1.6, label="第四项 $a^TR_db$")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("相对距离 $|m-n|$")
ax.set_ylabel("内积")
ax.set_title("Bias 的旋转内积随距离衰减")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
n = 512
m = n - 1
kk = rng.normal(size=(n, d))
q = rng.normal(size=d)
b2 = np.zeros(d)
b2[0::2] = 1.0
s_plain = rot(kk, np.arange(n)) @ rot(q, m)
s_bias = rot(kk + b2, np.arange(n)) @ rot(q, m)
for s, lab in ((s_plain, "无 Bias"), (s_bias, "有 Bias")):
    p = np.exp(s - s.max())
    p /= p.sum()
    ax.semilogy(np.arange(n)[::-1], p, lw=1.1, label=lab)
ax.set_xlabel("相对距离 $m-n$")
ax.set_ylabel("注意力权重")
ax.set_title("加 Bias 后注意力更集中在前方")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_08_rope_bias.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_rope_bias.png")
