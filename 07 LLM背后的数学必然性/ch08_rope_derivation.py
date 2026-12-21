# -*- coding: utf-8 -*-
"""
RoPE 的完整推导与数值核验。

  起点：希望存在 f 使  <f(q,m), f(k,n)> = g(q,k,m-n)。
  复数视角：设 f(q,m) = q e^{imθ}，则
      <f(q,m), f(k,n)> = Re[q k* e^{i(m-n)θ}] = g(q,k,m-n)
  矩阵视角：e^{imθ} 对应旋转矩阵 R_m = [[cos mθ, -sin mθ],[sin mθ, cos mθ]]，
      R_m^T R_n = R_{n-m}  =>  (R_m q)^T (R_n k) = q^T R_{n-m} k。
  远程衰减：theta_i = 10000^{-2i/d} 下，内积随 |m-n| 增大而衰减（高频振荡积分）。

参考：苏剑林《Transformer升级之路：2、博采众长的旋转式位置编码》
      https://spaces.ac.cn/archives/8265

运行：python ch08_rope_derivation.py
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

rng = np.random.default_rng(2)

d = 128
theta = 10000.0 ** (-2.0 * np.arange(d // 2) / d)


def rope(vec, p, th=theta):
    """按 p*theta_i 分块旋转，等价于复数相乘 e^{ip theta_i}。"""
    out = vec.copy()
    for i, t in enumerate(th):
        a, b = 2 * i, 2 * i + 1
        c, s = np.cos(p * t), np.sin(p * t)
        out[a] = c * vec[a] - s * vec[b]
        out[b] = s * vec[a] + c * vec[b]
    return out


def rope_complex(vec, p, th=theta):
    """把每两个分量看成一个复数 z，乘 e^{ip theta_i}。"""
    z = vec[0::2] + 1j * vec[1::2]
    z2 = z * np.exp(1j * p * th)
    out = np.empty_like(vec)
    out[0::2], out[1::2] = z2.real, z2.imag
    return out


# ---------- 1. 复数乘法 = 旋转矩阵 ----------
q = rng.normal(size=d)
p = 7
err_cplx = np.max(np.abs(rope(q, p) - rope_complex(q, p)))

# ---------- 2. 相对性：(R_m q)^T (R_n k) = q^T R_{n-m} k ----------
k = rng.normal(size=d)
err_rel = 0.0
for m in [0, 3, 11, 57]:
    for nn in [0, 5, 20, 64]:
        lhs = rope(q, m) @ rope(k, nn)
        rhs = q @ rope(k, nn - m)
        err_rel = max(err_rel, abs(lhs - rhs))

# ---------- 3. 远程衰减 ----------
def decay_curve(m_max, th):
    """1/(d/2) * sum_j |sum_{i<=j} e^{i m theta_i}|，作为衰减性的度量。"""
    ms = np.arange(m_max + 1)
    out = np.zeros_like(ms, dtype=float)
    for idx, m in enumerate(ms):
        S = np.cumsum(np.exp(1j * m * th))
        out[idx] = np.abs(S).mean()
    return ms, out


m_axis, decay_10k = decay_curve(256, theta)
_, decay_100 = decay_curve(256, 100.0 ** (-2.0 * np.arange(d // 2) / d))
_, decay_1 = decay_curve(256, np.ones(d // 2))

print("=== RoPE 数值核验（d = 128） ===")
print(f"复数乘法 vs 旋转矩阵：max|.| = {err_cplx:.2e}")
print(f"相对性 max|(R_m q)^T(R_n k) - q^T R_(n-m) k| = {err_rel:.2e}")
print("\n衰减度量 1/(d/2) * sum_j |S_j|：")
for dist in [1, 16, 64, 128, 256]:
    print(f"  距离 {dist:3d}: base=10000 -> {decay_10k[dist]:.4f}，"
          f"base=100 -> {decay_100[dist]:.4f}，theta=1 -> {decay_1[dist]:.4f}")

# ---------- 4. 相同差值、不同绝对位置给出相同打分 ----------
base_m = 40
offsets = [0, 7, 23]
scores = [[rope(q, base_m + s) @ rope(k, base_m + s - dd) for dd in range(0, 33)]
          for s in offsets]
err_shift = max(np.max(np.abs(np.array(scores[i]) - np.array(scores[0])))
                for i in range(len(offsets)))

print(f"\n相同相对距离、不同绝对位置：最大打分差 = {err_shift:.2e}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ax = axes[0]
ax.plot(m_axis, decay_10k, lw=2, label=r"$\theta_i=10000^{-2i/d}$")
ax.plot(m_axis, decay_100, lw=1.5, ls="--", label=r"$\theta_i=100^{-2i/d}$")
ax.plot(m_axis, decay_1, lw=1.2, ls=":", label=r"$\theta_i=1$（不衰减）")
ax.set_xlabel("相对距离 |m-n|")
ax.set_ylabel(r"$\frac{1}{d/2}\sum_j|S_j|$")
ax.set_title("(a) 远程衰减：底数越大，长程衰减越平缓")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
ax.set_ylim(bottom=0)

ax = axes[1]
dds = np.arange(0, 33)
for s, lab in zip(offsets, ["绝对位置 40", "绝对位置 47", "绝对位置 63"]):
    ax.plot(dds, scores[offsets.index(s)], "o-", ms=3, lw=1.2, label=lab)
ax.set_xlabel("相对距离 n-m")
ax.set_ylabel(r"$q^\top R_{n-m}k$")
ax.set_title(f"(b) 同差值不同绝对位置：打分完全重合（误差 {err_shift:.1e}）")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_08_rope_derivation.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_rope_derivation.png")
