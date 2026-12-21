# -*- coding: utf-8 -*-
"""
Sinusoidal 位置编码的溯源：从“相对位置是内积”与二阶泰勒展开反推三角式。

  二阶泰勒展开中唯一同时含 p_m, p_n 的交互项是 p_m^T H p_n。
  取 H = I，要求 <p_m, p_n> = g(m-n)。设 p_m 为 d/2 个二维旋转，
      p_m^T p_n = sum_i cos((m-n) theta_i) = g(m-n)，
  即 p_m = [sin(m theta_0), cos(m theta_0), ...]，正是 Sinusoidal 形式；
  theta_i = 10000^{-2i/d} 使该内积随 |m-n| 增大而衰减（振荡积分趋零）。

参考：苏剑林《Transformer升级之路：1、Sinusoidal位置编码追根溯源》
      https://spaces.ac.cn/archives/8231

运行：python ch08_sinusoidal_derivation.py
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

rng = np.random.default_rng(3)


def sin_pe(pos, dim, base=10000.0):
    """标准 Sinusoidal 位置编码，pos 为一维整数数组。"""
    theta = base ** (-2.0 * np.arange(dim // 2) / dim)
    ang = np.asarray(pos)[:, None] * theta[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1), theta


d = 128
P, theta = sin_pe(np.arange(64), d)

# ---------- 1. <p_m, p_n> 只依赖 m-n ----------
G = P @ P.T
err_dep = 0.0
for diff in range(1, 40):
    vals = [G[m, m + diff] for m in range(0, 64 - diff)]
    err_dep = max(err_dep, np.max(vals) - np.min(vals))
cos_sum = np.array([np.sum(np.cos(diff * theta)) for diff in range(64)])
err_formula = np.max(np.abs(np.array([G[0, m] for m in range(64)]) - cos_sum))

print("=== Sinusoidal 编码：内积即相对位置函数 ===")
print(f"相同差值 m-n 的内积最大波动 = {err_dep:.2e}")
print(f"内积 vs sum_i cos((m-n)theta_i) 的最大误差 = {err_formula:.2e}")

# ---------- 2. 一般对称阵 H：Toeplitz + Hankel ----------
H = np.diag(rng.uniform(0.5, 1.5, size=d))
Q = P @ H @ P.T
dH = np.diag(H)
Hs, Hc = dH[:d // 2], dH[d // 2:]          # sin 在前、cos 在后
even = 0.5 * (Hs + Hc)                      # cos((m-n)θ) 的系数
odd = 0.5 * (Hc - Hs)                       # cos((m+n)θ) 的系数（sin·sin 带负号）


def hankel_formula(m, n):
    return (np.sum(even * np.cos((m - n) * theta))
            + np.sum(odd * np.cos((m + n) * theta)))


err_h = max(abs(Q[m, n] - hankel_formula(m, n))
            for m in range(0, 64, 3) for n in range(0, 64, 3))
print(f"对角 H 下 p_m^T H p_n 的 (m-n, m+n) 分解误差 = {err_h:.2e}")

# ---------- 3. 远程衰减：不同 theta 方案 ----------
def mean_cos(ms, th):
    return np.array([np.mean(np.cos(mm * th)) for mm in ms])


ms = np.arange(0, 257)
th_10k = 10000.0 ** (-2.0 * np.arange(d // 2) / d)
th_1k = 1000.0 ** (-2.0 * np.arange(d // 2) / d)
t = np.linspace(1, 0, d // 2, endpoint=False)
th_pow = t ** 2

c10k, c1k, cpow = mean_cos(ms, th_10k), mean_cos(ms, th_1k), mean_cos(ms, th_pow)

print("\n归一化内积 (1/(d/2)) * <p_0, p_m>：")
for dist in [1, 16, 64, 128, 256]:
    print(f"  距离 {dist:3d}: base=10000 -> {c10k[dist]:+.4f}，"
          f"base=1000 -> {c1k[dist]:+.4f}，幂律 t^2 -> {cpow[dist]:+.4f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

ax = axes[0]
show = 48
im = ax.imshow(Q[:show, :show], origin="lower", cmap="RdBu_r")
ax.set_xlabel("位置 n")
ax.set_ylabel("位置 m")
ax.set_title("(a) $p_m^\\top H p_n$ 同时依赖 m-n 与 m+n")
plt.colorbar(im, ax=ax, fraction=0.046)

ax = axes[1]
for dim, ls in [(32, ":"), (128, "--"), (512, "-")]:
    Pj, th = sin_pe(np.arange(300), dim)
    vals = [Pj[0] @ Pj[k] / (dim / 2) for k in range(300)]
    ax.plot(vals, ls, lw=1.6, label=f"d = {dim}")
ax.set_xlabel("相对距离 m")
ax.set_ylabel(r"$\langle p_0,p_m\rangle\,/\,(d/2)$")
ax.set_title("(b) 维度越高，远程衰减越明显")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(ms, c10k, lw=2, label=r"$10000^{-2i/d}$")
ax.plot(ms, c1k, lw=1.5, ls="--", label=r"$1000^{-2i/d}$")
ax.plot(ms, cpow, lw=1.5, ls=":", label=r"幂律 $\theta_t=(1-t)^2$")
ax.set_xlabel("相对距离 m")
ax.set_ylabel("归一化内积")
ax.set_title("(c) 底数只是折中：多种 θ 方案都能衰减")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
ax.set_ylim(-0.5, 1.05)

plt.tight_layout()
plt.savefig("fig_07_08_sinusoidal_derivation.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_sinusoidal_derivation.png")
