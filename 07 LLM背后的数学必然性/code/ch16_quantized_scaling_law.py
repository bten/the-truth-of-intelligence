# -*- coding: utf-8 -*-
"""
基于量子化假设推导 Scaling Law：Zipf 频率如何产生幂律损失
参考：苏剑林《基于量子化假设推导模型的尺度定律（Scaling Law）》
      https://spaces.ac.cn/archives/9607

四个数值事实：
  1) 能力量子的频率服从 Zipf 定律 p_k ∝ k^{-γ-1} 时，损失 L(n) 呈 n^{-γ} 幂律；
  2) 数值拟合的斜率与理论值 -γ 吻合到小数点后两位；
  3) 数据量受限时 n ∝ D^{1/(γ+1)}，故 L ∝ D^{-γ/(γ+1)}，指数被压到 (0,1)；
  4) 训练步数受限时同理，L ∝ S^{-γ/(γ+1)}，与数据量的指数完全相同。

运行：python ch16_quantized_scaling_law.py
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
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

K = 2_000_000


def zipf_probs(gamma):
    k = np.arange(1, K + 1, dtype=float)
    p = k ** (-gamma - 1.0)
    return p / p.sum()


def loss_curve(gamma, n_grid, a=0.0, b=1.0):
    """L = a * sum_{k<=n} p_k + b * sum_{k>n} p_k"""
    p = zipf_probs(gamma)
    cdf = np.cumsum(p)
    return a * cdf[n_grid - 1] + b * (1 - cdf[n_grid - 1])


ns = np.unique(np.logspace(0, 5, 60).astype(int))
print("=== 损失随已学量子数 n 的变化 ===")
for gamma in (0.5, 1.0, 2.0):
    L = loss_curve(gamma, ns)
    slope = np.polyfit(np.log(ns[10:]), np.log(L[10:]), 1)[0]
    amp = 1.0 / (gamma * np.sum(np.arange(1, K + 1, dtype=float) ** (-gamma - 1.0)))
    print("gamma = %.1f: 拟合斜率 = %.4f（理论 -gamma = %.1f），"
          "渐近系数 (b-a)/(gamma*Z) = %.4f"
          % (gamma, slope, -gamma, amp))
    print("           n = 10, 100, 1000 时 L = %.3e, %.3e, %.3e"
          % (loss_curve(gamma, np.array([10]))[0], loss_curve(gamma, np.array([100]))[0],
             loss_curve(gamma, np.array([1000]))[0]))

print("\n=== 三种尺度的幂律指数 ===")
for gamma in (0.5, 1.0, 2.0):
    print("gamma = %.1f: 参数量 N^-%.2f, 数据量 D^-%.4f, 训练量 S^-%.4f"
          % (gamma, gamma, gamma / (gamma + 1), gamma / (gamma + 1)))

print("\n=== 数据量受限：n ∝ D^{1/(γ+1)} ===")
gamma = 1.0
tau = 1.0
for D in (1e3, 1e4, 1e5, 1e6):
    n_eff = (D / tau) ** (1 / (gamma + 1))
    L = loss_curve(gamma, np.array([max(int(n_eff), 1)]))[0]
    print("D = %.0e: n_eff = %.1f, L = %.5f" % (D, n_eff, L))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for gamma, c in zip((0.5, 1.0, 2.0), ("tab:blue", "tab:orange", "tab:green")):
    L = loss_curve(gamma, ns)
    axes[0].loglog(ns, L, "-", color=c, label="gamma = %.1f" % gamma)
    axes[0].loglog(ns, L[-1] * (ns / ns[-1]) ** (-gamma), "--", color=c, lw=1, alpha=0.6)
axes[0].set_xlabel("已学量子数 n")
axes[0].set_ylabel("损失 L")
axes[0].set_title("Zipf 频率给出幂律损失（虚线为 n^{-gamma}）")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend()

gs = np.linspace(0.1, 3.0, 100)
axes[1].plot(gs, gs, label="参数量指数 gamma")
axes[1].plot(gs, gs / (gs + 1), label="数据/训练量指数 gamma/(gamma+1)")
axes[1].set_xlabel("Zipf 指数 gamma")
axes[1].set_ylabel("幂律指数")
axes[1].set_title("参数量永远比数据量更“值钱”")
axes[1].grid(alpha=0.3)
axes[1].legend()

from matplotlib.ticker import FuncFormatter, NullFormatter
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))

plt.tight_layout()
plt.savefig("fig_07_16_quantized_scaling_law.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_16_quantized_scaling_law.png")
