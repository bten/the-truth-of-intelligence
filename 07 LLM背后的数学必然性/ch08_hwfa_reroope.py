# -*- coding: utf-8 -*-
"""
HWFA 遇见 ReRoPE：window 感受野约束与推理成本的定量核算
  - HWFA = (L-1) 层 Window RoPE Attention + 1 层 Full NoPE Attention；
  - 纯 HWFA 要求 (w_tilde-1)(L-1)+1 = alpha*N，window 被压得很小；
  - 把 Full 层换成 Full ReRoPE 后，window 可放大到 2~4 倍 N/L，成本仍很低。

参考：苏剑林《Transformer升级之路：14、当HWFA遇见ReRoPE》
      https://spaces.ac.cn/archives/9731

运行：python ch08_hwfa_reroope.py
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

N, L, NT = 512, 24, 4096      # 训练长度、层数、测试长度
print("=== HWFA 的 window 感受野约束 ===")
for wt in (16, 23, 32, 64):
    reach = (wt - 1) * (L - 1) + 1
    print(f"w_tilde={wt:>2}: 堆叠感受野 {reach:>4}，覆盖训练长度 N={N} 的 "
          f"{min(reach / N, 1.0) * 100:5.1f}%")
w_min = 1 + (N - 1) / (L - 1)
print(f"完全覆盖 N 所需的最小 window：w_tilde >= {w_min:.1f}")
print(f"原版 HWFA 只取 16：感受野 {15 * 23 + 1}，训练长度有 "
      f"{(1 - 346 / N) * 100:.1f}% 完全看不到")


def cost_ratio(nt, wt, f, rerope=True):
    """相对同层数全量 RoPE Attention 的注意力对数（pair）比例。"""
    win = (L - f) * nt * wt / 2.0
    full = f * nt * nt / 2.0 * (2.0 if rerope else 1.0)
    return (win + full) / (L * nt * nt / 2.0)


print("\n=== 推理成本（相对 24 层全量 RoPE 的注意力计算量）===")
print(f"{'方案':>22} {'N_test=512':>12} {'N_test=4096':>12}")
schemes = [
    ("ReRoPE（全部层双算）", lambda n: 2.0),
    ("HWFA2 w64-f1", lambda n: cost_ratio(n, 64, 1)),
    ("HWFA2 w64-f2", lambda n: cost_ratio(n, 64, 2)),
    ("HWFA2 w32-f2", lambda n: cost_ratio(n, 32, 2)),
    ("HWFA w16-f1（单算）", lambda n: cost_ratio(n, 16, 1, rerope=False)),
]
for name, fn in schemes:
    print(f"{name:>22} {fn(512) * 100:>11.1f}% {fn(4096) * 100:>11.1f}%")

# ---------- ReRoPE 在分块实现下的额外代价 ----------
B = 128
nb = NT // B
block_pairs = nb * (nb + 1) // 2
print("\n=== 分块（block=%d, N=%d）下 ReRoPE 的双算块 ===" % (B, NT))
print(f"因果块对总数 {block_pairs}")
for w in (256, 200):
    straddle = 0
    for qi in range(nb):
        for qj in range(qi + 1):
            lo, hi = (qi - qj - 1) * B + 1, (qi - qj) * B
            if lo <= w <= hi:
                straddle += 1
    print(f"w={w:>3}: 跨边界块对 {straddle} 个，占 {straddle / block_pairs * 100:.1f}%")
print("即使 w 与块长对齐，也只有 5.7% 的块对需要双算，绝大多数块仍可单算")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
wts = np.arange(8, 81)
reach = (wts - 1) * (L - 1) + 1
ax.plot(wts, reach, lw=1.5, label="堆叠感受野")
ax.axhline(N, color="C3", ls="--", lw=1, label="训练长度 $N=512$")
ax.axvline(16, color="C2", ls=":", lw=1, label="原版 HWFA $\\tilde w=16$")
ax.axvline(64, color="C1", ls=":", lw=1, label="HWFA2 $\\tilde w=64$")
ax.set_xlabel("window 感受野 $\\tilde w$")
ax.set_ylabel("感受野")
ax.set_title("HWFA 的 window 必须足够大才能覆盖训练长度")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
nts = np.geomspace(512, 16384, 40)
ax.loglog(nts, np.full_like(nts, 200.0), label="ReRoPE 全层双算")
ax.loglog(nts, [100 * cost_ratio(n, 64, 2) for n in nts], label="HWFA2 $\\tilde w$=64, f=2")
ax.loglog(nts, [100 * cost_ratio(n, 32, 1) for n in nts], label="HWFA2 $\\tilde w$=32, f=1")
ax.set_xlabel("测试长度 $N_{test}$")
ax.set_ylabel("成本（相对全量 RoPE，%）")
ax.set_title("Window 层把推理成本压到 10% 量级")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_08_hwfa_reroope.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_hwfa_reroope.png")
