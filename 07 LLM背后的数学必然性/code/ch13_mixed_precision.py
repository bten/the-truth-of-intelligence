# -*- coding: utf-8 -*-
"""
混合精度训练：FP16 的下溢边界与损失放大（loss scaling）

参考：苏剑林《在bert4keras中使用混合精度和XLA加速训练》
      https://spaces.ac.cn/archives/9059

FP16 的表示范围约为 [6e-8, 65504]：
  * 小于 2^-24 ≈ 5.96e-8 的正数被舍入为 0（下溢），该参数的梯度信息彻底丢失；
  * 大于 65504 溢出为 inf。
把 loss 乘以 S 等价于把所有梯度乘以 S，于是对梯度 g：
      下溢条件  S|g| < 2^-24   <=>  |g| < 2^-24 / S
      溢出条件  S|g| > 65504   <=>  |g| > 65504 / S
所以 S 的有效区间是
      2^-24 / min|g|  <=  S  <=  65504 / max|g|.
本脚本用对数正态梯度分布核对下溢/溢出比例，并验证：
  Adam 的更新 m/sqrt(v) 对 loss 的整体缩放不变，故 loss scaling 不改变轨迹。

运行：python ch13_mixed_precision.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(5)
out_dir = os.path.dirname(os.path.abspath(__file__))

FP16_MIN_SUB = 2.0 ** -24          # 5.9604645e-8
FP16_MAX = 65504.0

# 梯度幅度：log10|g| ~ N(-6, 1.5)，跨越 1e-10 ~ 1e-2
N = 400000
logg = rng.normal(-6.0, 1.5, size=N)
g = 10.0 ** logg

print("=== 梯度分布（log10|g| ~ N(-6, 1.5)）===")
print("|g| 中位数 = %.2e，1%% 分位 = %.2e，99%% 分位 = %.2e"
      % (np.median(g), np.percentile(g, 1), np.percentile(g, 99)))
print("小梯度占比：|g| < 2^-24 = %.1f%%，|g| < 1e-6 = %.1f%%"
      % (100 * (g < FP16_MIN_SUB).mean(), 100 * (g < 1e-6).mean()))

scales = np.array([1, 10, 100, 300, 1000, 3000, 10000, 30000])
print("\n=== 不同 loss scale S 下的 FP16 量化结果 ===")
print("     S    下溢为0   溢出为inf   有效保留   相对舍入误差(中位)")
under, over, keep, relr = [], [], [], []
with np.errstate(over="ignore"):
    for S in scales:
        gs = np.float16(S * g).astype(np.float64) / S
        zero = np.mean(gs == 0)
        inf = np.mean(~np.isfinite(gs))
        ok = 1 - zero - inf
        mask = (gs != 0) & np.isfinite(gs)
        rel = np.median(np.abs(gs[mask] - g[mask]) / g[mask])
        under.append(zero); over.append(inf); keep.append(ok); relr.append(rel)
        print("%6d   %7.2f%%   %7.2f%%   %7.2f%%      %.2e"
              % (S, 100 * zero, 100 * inf, 100 * ok, rel))

print("注：实测下溢比例略低于 P(|g|<2^-24)，因为就近舍入会先把一部分值"
      "落到最小次正规数 2^-24 上。")
S_lo = FP16_MIN_SUB / g.min()
S_hi = FP16_MAX / g.max()
print("\n按全体分量的极值算：S_min = 2^-24/min|g| = %.2e，S_max = 65504/max|g| = %.2e"
      % (S_lo, S_hi))
print("梯度动态范围 max|g|/min|g| = %.2e；只要它超过 65504/2^-24 = %.2e，"
      "就不存在同时覆盖所有分量的单一 S" % (g.max() / g.min(), FP16_MAX / FP16_MIN_SUB))
print("实践只要求覆盖绝大多数分量：S=1000 时仍有 %.2f%% 的梯度被保留"
      % (100 * keep[list(scales).index(1000)]))

# ----------------------------------------------------------------------
# Adam 对整体缩放不变
# ----------------------------------------------------------------------
def adam_traj(S, steps=200, lr=0.1):
    theta, m, v = np.array([0.0]), 0.0, 0.0
    hist = []
    for t in range(1, steps + 1):
        grad = (theta - 3.0) * S                     # loss 被放大 S 倍
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        mh = m / (1 - 0.9 ** t)
        vh = v / (1 - 0.999 ** t)
        theta = theta - lr * mh / (np.sqrt(vh) + 1e-8)
        hist.append(theta[0])
    return np.array(hist)

t1, t1000 = adam_traj(1.0), adam_traj(1000.0)
print("\n=== Adam 的尺度不变性 ===")
print("S=1 与 S=1000 的轨迹最大偏差 = %.2e（应当为机器精度）"
      % np.abs(t1 - t1000).max())
print("两条轨迹最终 theta：%.10f vs %.10f" % (t1[-1], t1000[-1]))

# ----------------------------------------------------------------------
# 极小梯度参数：不放大就直接冻结
# ----------------------------------------------------------------------
print("\n=== 极小梯度参数在 FP16 中的命运 ===")
g_small = 3e-9
for S in (1.0, 100.0, 1000.0):
    q = float(np.float16(S * g_small)) / S
    print("S=%6.0f：fp16(S*g) = %.3e，量化后梯度 = %.3e，%s"
          % (S, float(np.float16(S * g_small)), q,
             "已下溢为 0，参数不再更新" if q == 0 else "保留，参数继续更新"))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].loglog(scales, 100 * np.array(under), "o-", label="下溢为 0")
axes[0].loglog(scales, 100 * np.array(over), "s-", label="溢出为 inf")
axes[0].loglog(scales, 100 * np.array(keep), "^-", label="有效保留")
axes[0].axvline(1000, color="k", ls=":", label="S=1000")
axes[0].set_xlabel("loss scale S")
axes[0].set_ylabel("梯度分量占比 (%)")
axes[0].set_title("S 太小下溢、太大溢出：中间是可用的窗口")
axes[0].legend()
axes[0].grid(alpha=0.3, which="both")

axes[1].plot(t1, label="S=1", color="#2b6cb0")
axes[1].plot(t1000, "--", label="S=1000", color="#dd6b20")
axes[1].set_xlabel("Adam 步数")
axes[1].set_ylabel("theta")
axes[1].set_title("Adam 下 loss scaling 不改变轨迹")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_13_mixed_precision.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_13_mixed_precision.png")
