# -*- coding: utf-8 -*-
"""
RoPE 是一种 β 进制编码：底数 10000 从何而来，以及 PI / NTK 的进制解释
  - d 维 RoPE 相当于 d/2 位 β 进制，β = 10000^(2/d)，故 β^(d/2) = 10000；
  - 位置内插 = 把 n 换成 n/k；NTK-aware = 把底数换成 β·k^(2/d)（即 10000k）；
  - NTK-old 与 NTK-fixed 的差别：后者在取 cos/sin 前多除一个 λ。

参考：苏剑林《Transformer升级之路：10、RoPE是一种β进制编码》
      https://spaces.ac.cn/archives/9675

运行：python ch08_rope_beta_encoding.py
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

d = 128
beta = 10000.0 ** (2.0 / d)
n_digit = d // 2
m = np.arange(1, n_digit + 1)
print("=== 底数与容量 ===")
print(f"d={d}: beta = {beta:.6f}，beta^(d/2) = {beta ** n_digit:.6f}")
print(f"beta 与 1 的差只有 {beta - 1:.4f}，因此需要 {n_digit} 位才有足够容量")
print(f"能表示的最大位置：{beta ** n_digit:.0f}（正是 RoPE 里的 10000）")


def beta_digits(n, base, nd):
    """n 的 base 进制各位（从低位到高位）；base 允许是实数。"""
    out = np.zeros(nd)
    x = float(n)
    for k in range(nd):
        q = np.floor(x / base)                      # 高位部分
        out[k] = x - q * base                       # 当前位数字
        x = q
    return out


print("\n=== 位置 n 的 β 进制分解 ===")
for n in (2024, 4095, 9999):
    dg = beta_digits(n, beta, n_digit)
    rec = np.sum(dg * beta ** np.arange(n_digit))
    nz = int(np.sum(dg > 1e-12))
    print(f"n={n:>4}: 非零位 {nz:>2}/{n_digit}，重构误差 {abs(rec - n):.2e}")

print("\n=== 三种扩展的进制解释（k=8）===")
k = 8.0
lam = k ** (2.0 / d)
beta_new = beta * lam
print(f"PI：n -> n/k，等价于把所有相位乘以 1/{k:.0f}")
print(f"NTK：底数 beta -> beta*k^(2/d) = {beta_new:.6f}，"
      f"(beta*lam)^(d/2) = {beta_new ** n_digit:.1f} = 10000k")
print(f"lambda = k^(2/d) = {lam:.6f}，每位的步长只放大 {(lam - 1) * 100:.2f}%")

theta = beta ** (-(m - 1))
schemes = {
    "直接外推": np.ones_like(theta),
    "PI": np.ones_like(theta) / k,
    "NTK-old": lam ** (-(m - 1)),
    "NTK-fixed": (1.0 / lam) * lam ** (-(m - 1)),
}
print("\n=== 相对基线的相位倍率 ===")
print(f"{'方案':>10} {'最高频':>8} {'最低频':>8}")
for name, r in schemes.items():
    print(f"{name:>10} {r[0]:>8.4f} {r[-1]:>8.5f}")
print("NTK 在最高频几乎不动（外推），在最低频与 PI 接近（内插）")

# 覆盖圈数
N = 512
print("\n=== 训练长度 N=512 时最低频走过的圈数 ===")
for name in ("直接外推", "NTK-fixed"):
    r = schemes[name]
    turns = (theta[-1] * r[-1]) * N / (2 * np.pi)
    print(f"{name:>10}: {turns:.4f} 圈")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
for name in ("直接外推", "PI", "NTK-old", "NTK-fixed"):
    ax.semilogy(m, schemes[name], lw=1.3, label=name)
ax.set_xlabel("维度序号 $m$（从高频到低频）")
ax.set_ylabel("相对基线的相位倍率")
ax.set_title("$k=8$：高频外推、低频内插")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ns = np.arange(1, 10001)
dg = beta_digits(4095, beta, n_digit)
ax.bar(np.arange(n_digit), dg, width=0.8)
ax.axhline(beta, color="C3", ls="--", lw=1, label=r"进位基数 $\beta$")
ax.set_xlabel("位数（低位到高位）")
ax.set_ylabel("该位数字")
ax.set_title("4095 的 $\\beta$ 进制分解（共 64 位）")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_08_rope_beta_encoding.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_rope_beta_encoding.png")
