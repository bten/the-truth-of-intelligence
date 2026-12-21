# -*- coding: utf-8 -*-
"""重计算（gradient checkpointing）的显存-计算权衡。

对 L 层网络，普通反向传播要保存每一层的激活，峰值显存 ~ L。
若每隔 k 层只保存一个检查点，反向时从最近的检查点重算这一段的前向：
    峰值显存 ~ ceil(L/k) + (k-1)，
    额外计算 ~ L 层前向（每层被重算一次）。
连续优化 k ~ sqrt(L)，于是显存从 O(L) 降到 O(sqrt(L))，计算从 3L 增到 4L
（按前向 1、反向 2 计），即约 +33%。本脚本只给复杂度账本，不测墙钟时间。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["axes.unicode_minus"] = False
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
except Exception:
    pass

out_dir = os.path.dirname(os.path.abspath(__file__))

Ls = [6, 12, 24, 48]
print("=== 重计算的峰值显存与批量倍率 ===")
records = {}
for L in Ls:
    ks = np.arange(1, L + 1)
    peak = np.ceil(L / ks).astype(int) + ks - 1
    imin = int(np.argmin(peak))
    records[L] = (ks, peak, int(ks[imin]), int(peak[imin]))
    print("L=%2d  最优 k=%2d  峰值=%2d  比例=%.4f  批量倍率=%.2f  连续 2sqrt(L)=%.3f"
          % (L, ks[imin], peak[imin], peak[imin] / L, L / peak[imin],
             2.0 * np.sqrt(L)))

print("\n计算账本（前向=1，反向=2）：普通 3L，重计算 4L，相对开销=%.4f"
      % (1.0 / 3.0))
for L in [12, 24, 48]:
    kbest = records[L][2]
    print("L=%d 时 k=%d -> %d 个检查点" % (L, kbest, int(np.ceil(L / kbest))))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

ax = axes[0]
for L in Ls:
    ks, peak, kbest, pbest = records[L]
    ax.plot(ks, peak, lw=2, label="L=%d" % L)
    ax.plot([kbest], [pbest], "o", ms=6)
ax.set_xlabel("检查点间隔 k")
ax.set_ylabel("峰值激活数")
ax.set_title("峰值显存随 k 的变化（圆点为最优）")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1]
Ls_arr = np.array(Ls)
best_peak = np.array([records[L][3] for L in Ls])
ax.plot(Ls_arr, Ls_arr, "o--", label="普通（L）")
ax.plot(Ls_arr, best_peak, "o-", label="重计算（最优 k）")
ax.plot(Ls_arr, 2 * np.sqrt(Ls_arr), "s:", label=r"$2\sqrt{L}$")
ax.set_xlabel("层数 L")
ax.set_ylabel("峰值激活数")
ax.set_title("O(L) -> O(sqrt(L))")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_13_recompute.png"), dpi=150)
print("\n图已保存：fig_07_13_recompute.png")
