# -*- coding: utf-8 -*-
"""
什么时候多进程的加速比可以大于 1（即超过进程数 p）？
（苏剑林《什么时候多进程的加速比可以大于1？》 https://spaces.ac.cn/archives/7031）

Amdahl 定律假设工作量 W 与分块方式无关：
    T_p = W/p + O,   S_p = W / (W/p + O) <= p.
但词频统计里"每次操作的成本"依赖于局部字典的规模 k：c(k)=a+b(k/K)^s。
分成 p 块后每块的 k 变成 N/p，于是总工作量本身也缩小：
    W_p = p * sum_{k=1}^{N/p} c(k) ≈ aN + b K^{-s} N^{s+1}/((s+1) p^s).
真正可比的是"工作量之比"与"时间之比"：
    S_p = W_1 / (W_p/p + O).
当 s>0（成本随状态规模增长，且 c 是凸的）时，W_p 按 p^{-s} 缩小，时间再除一次 p，
于是 S_p 可按 p^{1+s} 增长；s=0 时退回 Amdahl。本脚本用离散求和核验这条分界。
运行：python ch10_superlinear_speedup.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

out_dir = os.path.dirname(os.path.abspath(__file__))

N = 1_000_000      # 待处理条目数
K = 100_000        # 成本翻倍的规模尺度
MERGE = 150_000    # 汇总 p 个局部表的串行开销（与 p 近似无关）


_WORK_CACHE = {}


def work(s, p):
    """总工作量：p 个进程，各处理 N/p 条，成本 c(k)=1+(k/K)^s（s=0 时恒为 1）。"""
    key = (s, p)
    if key in _WORK_CACHE:
        return _WORK_CACHE[key]
    n_local = N / p
    k = np.arange(1, int(n_local) + 1, dtype=float)
    if s == 0:
        val = p * float(len(k))
    else:
        val = p * np.sum(1.0 + (k / K) ** s)
    _WORK_CACHE[key] = val
    return val


def speedup(s, p):
    return work(s, 1) / (work(s, p) / p + MERGE)


ps = np.array([1, 2, 4, 8, 10, 16, 32, 64])

print("=== 不同成本弹性 s 下的加速比 ===")
for s in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
    vals = ", ".join("p=%d: %.4f" % (p, speedup(s, p)) for p in [2, 4, 10, 32])
    print("s=%.2f  %s" % (s, vals))

print("\n=== 固定工作量（Amdahl）===")
for p in [2, 4, 10, 32, 64]:
    amdahl = p / (1 + p * MERGE / N)
    print("p=%2d：W/p+O 模型加速比 %.6f" % (p, amdahl))
print("p->inf 的上限 N/MERGE = %.6f" % (N / MERGE))

print("\n=== s=1 时的 p 扫描（对比 S=p）===")
for p in [2, 4, 8, 10, 16, 32, 64]:
    rel_time = (work(1.0, p) / p + MERGE) / (work(1.0, 1) / p)
    print("p=%2d：S=%.6f，S/p=%.6f，T_p/(W_1/p)=%.6f，W_p/W_1=%.6f"
          % (p, speedup(1.0, p), speedup(1.0, p) / p, rel_time,
             work(1.0, p) / work(1.0, 1)))

print("\n=== 找到 S(10)=10 的临界 s ===")


def work_cont(s, p):
    """连续近似：sum_{k<=N/p}(k/K)^s ≈ K^{-s}(N/p)^{s+1}/(s+1)。"""
    return N + K ** (-s) * N ** (s + 1) / ((s + 1) * p ** s)


def speedup_cont(s, p):
    return work_cont(s, 1) / (work_cont(s, p) / p + MERGE)


lo, hi = 0.0, 2.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if speedup_cont(mid, 10) < 10:
        lo = mid
    else:
        hi = mid
print("s* ≈ %.6f（连续近似，与离散求和相差 <1e-5）" % (0.5 * (lo + hi)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ax = axes[0]
for s, color in zip([0.0, 0.5, 1.0, 1.5, 2.0],
                    ["#4C72B0", "#55A868", "#DD8452", "#C44E52", "#8172B3"]):
    ax.plot(ps, [speedup(s, p) for p in ps], "o-", color=color,
            label=f"s={s:.1f}")
ax.plot(ps, ps, "k--", lw=1.2, label="S=p")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("进程数 p")
ax.set_ylabel(r"加速比 $S_p$")
ax.set_title("成本随状态规模增长时，$S_p$ 可以越过 $p$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
for s, color in zip([0.0, 0.5, 1.0, 1.5, 2.0],
                    ["#4C72B0", "#55A868", "#DD8452", "#C44E52", "#8172B3"]):
    ratio = [(work(s, p) / p + MERGE) / (work(s, 1) / p) for p in ps]
    ax.plot(ps, ratio, "o-", color=color, label=f"s={s:.1f}")
ax.axhline(1.0, color="k", ls="--", lw=1.2, label="固定工作量的理想并行")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("进程数 p")
ax.set_ylabel(r"$T_p\,/\,(W_1/p)$")
ax.set_title(r"曲线低于 1 即 $S_p>p$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_03_10_superlinear_speedup.png"), dpi=150)
print("\n图已保存：fig_03_10_superlinear_speedup.png")
