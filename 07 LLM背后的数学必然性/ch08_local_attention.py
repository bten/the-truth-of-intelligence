# -*- coding: utf-8 -*-
"""
长度外推与局部注意力：一个 Attention Mask 同时消掉两种"长度不一致"
  - 不一致一：用到了没训练过的位置编码；不一致二：注意力熵随 token 数变大；
  - 局部窗口 = 训练长度 N 时，每个 token 只看 N 个、相对位置 <N，两问题同时消失；
  - ALiBi / KERPLE / Sandwich / XPOS 都是这一窗口的"光滑版"。

参考：苏剑林《Transformer升级之路：7、长度外推性与局部注意力》
      https://spaces.ac.cn/archives/9431

运行：python ch08_local_attention.py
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
N, NT = 512, 4096
print("=== 两种不一致 ===")
print(f"全量注意力：最大相对位置 {NT-1}（训练只见过 {N-1}），"
      f"每个 token 平均看 {NT//2} 个 token（训练时 {N//2}）")
print(f"窗口掩码（窗口 {N}）：最大相对位置 {N-1}，每个 token 至多看 {N} 个")

# 注意力熵：固定 logit 规模，比较全量与窗口
d = 64
print("\n=== 注意力熵（随机 q,k，logit 放大 2 倍）===")
for n in (512, 1024, 2048, 4096):
    Q = rng.normal(size=(100, d))
    K = rng.normal(size=(100, n, d))
    logits = 2.0 * np.einsum("id,ind->in", Q, K) / np.sqrt(d)
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    H_full = -np.sum(p * np.log(p + 1e-30), axis=1).mean()
    pw = p[:, -N:]                              # 只看最后 N 个
    pw = pw / pw.sum(axis=1, keepdims=True)
    H_win = -np.sum(pw * np.log(pw + 1e-30), axis=1).mean()
    print(f"n={n:>4}: 全量熵 {H_full:.3f}（log n = {np.log(n):.3f}），"
          f"窗口熵 {H_win:.3f}（log N = {np.log(N):.3f}）")

# ---------- 各方案的有效窗口 ----------
eps = 1e-3
print("\n=== 各方案把相对分数压到 1e-3 所需的距离 ===")
for lam in (0.02, 0.05, 0.1):
    print(f"ALiBi  lambda={lam:<5}: d = {np.log(1/eps)/lam:>6.0f}")
for r2 in (0.5, 1.0, 2.0):
    print(f"KERPLE d^{r2:<3}         : d = {(np.log(1/eps))**(1/r2):>6.0f}")
xi = 0.9
print(f"XPOS xi={xi}         : d = {np.log(eps)/np.log(xi):>6.0f}")

# Sandwich 的 p_m·p_n
dd = np.arange(0, 1025)
th = 10000.0 ** (-np.arange(d // 2) / (d // 2))
sand = np.cos(np.outer(dd, th)).sum(axis=1)
first_small = int(np.argmax(np.abs(sand) < 1.0))
print(f"Sandwich：p_m·p_n 在 d=0 为 {sand[0]}，"
      f"首次 |dot|<1 在 d={first_small}，"
      f"d=512 时为 {sand[512]:.2f}（振荡下降）")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
L = 64
w = 16
mask = (np.subtract.outer(np.arange(L), np.arange(L)) < w).astype(float)
ax.imshow(mask, cmap="Blues", origin="upper")
ax.set_title("局部窗口掩码（$L=64,w=16$）")
ax.set_xlabel("key")
ax.set_ylabel("query")

ax = axes[1]
ds = np.arange(0, 1025)
ax.semilogy(ds, np.exp(-0.05 * ds), lw=1.3, label="ALiBi $\\lambda=0.05$")
ax.semilogy(ds, np.exp(-ds ** 0.5), lw=1.3, label="KERPLE $d^{0.5}$")
ax.semilogy(ds, 0.9 ** ds, lw=1.3, label="XPOS $\\xi=0.9$")
ax.semilogy(ds, np.maximum(sand / sand[0], 1e-12), lw=1.3,
            label="Sandwich（归一化）")
ax.axhline(eps, color="k", ls="--", lw=1, label="$10^{-3}$")
ax.set_xlabel("相对距离 $d$")
ax.set_ylabel("相对权重")
ax.set_title("四种局部化偏置的衰减速度")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_08_local_attention.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_local_attention.png")
