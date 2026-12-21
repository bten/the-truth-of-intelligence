# -*- coding: utf-8 -*-
"""
位置鲁棒性：随机位置训练如何把"长度外推"变成"序的外推"
  - 连续位置训练：位置 id 与相位一一对应，超出训练长度即 OOD；
  - 随机位置训练：从 [0, L) 中取 N 个递增位置，模型只能依赖"序"；
  - 等均值随机位置：n ~ Exp(mean=N)，再在 [0,n] 上均匀取 N 个点，
    均值与标准差都是 N，按 3 sigma 可外推到约 4N。

参考：苏剑林《Transformer升级之路：8、长度外推性与位置鲁棒性》
      https://spaces.ac.cn/archives/9444

运行：python ch08_position_robustness.py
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
N, M, L = 40, 500, 2048          # 训练长度、测试长度、随机位置的上界

print("=== 三种位置方案的平均间隔 ===")
print(f"连续位置：训练间隔 1，测试间隔 1（但 >N 的位置从未出现）")
print(f"随机位置 [0,{L}) 取 {N} 个：训练平均间隔 {L / N:.1f}，"
      f"测试均匀取点的间隔 {M / N:.1f}，相差 {L / M:.1f} 倍")
print("间隔差这么多仍然有效，说明模型依赖的是位置序列的'序'而不是具体 id")

# 随机不重复取点
p_rand = np.sort(rng.permutation(L)[:N])
print(f"\n一组随机位置示例（前 8 个）：{p_rand[:8]}")
print(f"相邻间隔均值 {np.diff(p_rand).mean():.1f}，标准差 {np.diff(p_rand).std():.1f}")

# 等均值随机位置
print("\n=== 等均值随机位置（指数分布）===")
ns = rng.exponential(scale=N, size=200000)
print(f"采样长度 n：均值 {ns.mean():.1f}，标准差 {ns.std():.1f}")
print(f"n/N 的 95% 分位 {np.quantile(ns, 0.95) / N:.2f}，"
      f"99% 分位 {np.quantile(ns, 0.99) / N:.2f}")
print(f"P(n > 4N) = {np.mean(ns > 4 * N):.4f}，理论 e^-4 = {np.exp(-4):.4f}")
print("泊松分布均值=方差=N，3 sigma 只能到 N+3sqrt(N)：", end="")
print(f"N=64 时仅 {64 + 3 * np.sqrt(64)}，即 1.4 倍")

# 位置鲁棒性：同一秩对应的相位差只依赖间隔
theta = 0.01
p1 = np.array([1.0, 3.0, 5.0])
p2 = np.array([2.0, 4.0, 8.0])
gap1 = p1[-1] - p1[0]
gap2 = p2[-1] - p2[0]
print("\n=== 序等价：两个递增序列的端点相位差 ===")
print(f"[1,3,5] 的相位差 {gap1 * theta:.3f}；[2,4,8] 的相位差 {gap2 * theta:.3f}")
print("秩相同但相位差不同，说明随机位置训练迫使模型学习'单调递增'这个等价类")

# 覆盖度：随机位置的最大间隔
gaps = np.diff(p_rand)
print(f"\n随机位置的间隔：最大 {gaps.max():.0f}，"
      f"超出一倍平均间隔的比例 {np.mean(gaps > L / N):.3f}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(np.arange(N), np.arange(N), "k--", lw=1, label="连续位置")
ax.plot(np.arange(N), p_rand, "o-", ms=3, label="随机位置")
ax.plot(np.arange(N), np.linspace(0, M, N), "s-", ms=3, label="测试均匀取点")
ax.set_xlabel("token 序号")
ax.set_ylabel("位置 id")
ax.set_title("随机位置训练：斜率不同，序相同")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
xs = np.linspace(0, 8, 400)
ax.plot(xs, np.exp(-xs), lw=1.5, label="指数分布 $e^{-n/N}$")
ax.plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), lw=1.2,
        label="正态近似（$\\mu=\\sigma=N$）")
ax.axvline(4, color="C3", ls="--", lw=1, label="$n=4N$")
ax.set_xlabel("$n/N$")
ax.set_ylabel("密度")
ax.set_title("等均值采样的尾部：约 1.8% 的样本超过 $4N$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_08_position_robustness.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_position_robustness.png")
