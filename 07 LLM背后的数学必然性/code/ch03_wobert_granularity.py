"""WoBERT：词粒度把序列长度除以 r，省下的到底是 r 还是 r^2。

每层每 token 的计算量约 4*n*d^2（投影+FFN，对 n 线性）+ 2*n^2*d（注意力，对 n 二次）。
词粒度把 n 换成 n/r，于是加速比

    S(r, n) = [4 n d^2 + 2 n^2 d] / [4 (n/r) d^2 + 2 (n/r)^2 d]
            = r * (2d + n) / (2d + n/r)

极限很干净：n << d 时 S -> r，n >> d 时 S -> r^2。因为 d=768 而句子只有几百 token，
中文词粒度只落在"接近 r、远离 r^2"的那一侧，这解释了实测只有 1.16~1.28 倍。
本脚本画出 S(r,n)、注意力占比，以及长度缩短对序列级成功率 p^(L/r) 的影响。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = 768
ns = np.array([32, 64, 128, 256, 512, 1024, 2048, 4096])

print(f"attention FLOP share = n/(2d+n):")
for n in [128, 256, 512, 1024]:
    print(f"  n={n:4d}: {n/(2*d+n):.4f}")

for r in [1.2, 1.5, 2.0]:
    row = [r * (2 * d + n) / (2 * d + n / r) for n in [128, 256, 512, 1024]]
    print(f"r={r:.1f}: S(n=128/256/512/1024) = " + "/".join(f"{v:.4f}" for v in row))
    print(f"       asymptote r^2 = {r*r:.2f}, n=512 reaches {row[2]/(r*r):.1%} of it")

# 反解：由实测加速比反推有效压缩率 r
measured = {128: 1.16, 256: 1.22, 512: 1.28}
print("effective r inverted from measured speedups:")
for n, s in measured.items():
    a = 2 * d + n
    b = -2 * d * s
    c = -s * n
    r_eff = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    print(f"  n={n:4d}, S={s:.2f} -> r_eff={r_eff:.4f}")

# 长度缩短对序列级成功率的影响：p^(L/r)
p = 0.99
Ls = np.arange(8, 129)
for r in [1.0, 1.5, 2.0]:
    print(f"r={r:.1f}: p^(L/r) at L=64 is {p**(64/r):.4f}")

# 每 token 成本分解（相对值）
n0 = 512
lin = 4 * n0 * d ** 2
quad = 2 * n0 ** 2 * d
print(f"cost at n={n0}: linear={lin/1e9:.3f}G, attention={quad/1e9:.3f}G, "
      f"share={quad/(lin+quad):.4f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
for r in [1.2, 1.5, 2.0]:
    ax.plot(ns, [r * (2 * d + n) / (2 * d + n / r) for n in ns], label=f"r={r}")
ax.axhline(2.25, color="gray", ls=":", lw=1)
ax.axhline(1.5, color="gray", ls=":", lw=1)
ax.plot(list(measured.keys()), list(measured.values()), "ko", ms=6,
        label="measured (WoBERT)")
ax.set_xscale("log", base=2)
ax.set_xlabel("character-level length n")
ax.set_ylabel("speedup over char-level")
ax.set_title("$S=r(2d+n)/(2d+n/r)$: near $r$, far from $r^2$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.plot(ns, ns / (2 * d + ns), "o-")
ax.axvline(512, color="tab:red", ls="--", lw=1, label="n=512")
ax.set_xscale("log", base=2)
ax.set_xlabel("n")
ax.set_ylabel("attention share of FLOPs")
ax.set_title("attention stays a quarter or less")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
for r, style in [(1.0, "o-"), (1.5, "s-"), (2.0, "^-")]:
    ax.plot(Ls, p ** (Ls / r), style, ms=3, label=f"r={r}")
ax.set_ylim(0, 1.02)
ax.set_xlabel("character length L")
ax.set_ylabel(r"$p^{L/r}$ at $p=0.99$")
ax.set_title("shorter sequences: milder error accumulation")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_03_wobert_granularity.png", dpi=150, bbox_inches="tight")
print("saved fig_07_03_wobert_granularity.png")
