# -*- coding: utf-8 -*-
"""
初始化的几何视角：高维随机矩阵为什么近似正交
（苏剑林《从几何视角来理解模型参数的初始化策略》 https://spaces.ac.cn/archives/7180）

取 x,y ~ p，均值 0、方差 1/n，则
    E<x,y> = 0,   Var(<x,y>) = n·(1/n²) = 1/n,
所以两个随机向量的内积以 O(1/√n) 的幅度围绕 0；同时
    ||x||² = n·(1/n) = 1。
因此 n×n、元素 ~ N(0,1/n) 的矩阵 W 满足 W^T W ≈ I，且
    E||W^T W - I||_F² = n + 1,   RMS ≈ 1/√n。
这正是 Xavier/LeCun 初始化的几何内容：初始化不是"调方差"，而是
让线性层在期望意义下成为一个近似等距映射。

对 W∈R^{m×n}，取方差 1/m 时 E||Wx||²=||x||²，且 m≥n 时 W^T W≈I_n；
ReLU 把约一半坐标置零，模长变为 1/√2，故 He 初始化把方差乘 2。

本脚本数值核验这些结论。

运行：python ch06_init_geometry.py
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

rng = np.random.default_rng(7180)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 方阵：W^T W 与单位阵的偏差
# ----------------------------------------------------------------------
ns = np.array([16, 32, 64, 128, 256, 512, 1024])
rms_meas, rms_theory = [], []
for n in ns:
    W = rng.normal(size=(n, n)) / np.sqrt(n)
    E = W.T @ W - np.eye(n)
    rms_meas.append(np.sqrt(np.mean(E ** 2)))
    rms_theory.append(np.sqrt(n + 1) / n)
print("=== 方阵：W^T W ≈ I 的误差 ===")
for n, a, b in zip(ns, rms_meas, rms_theory):
    print("n=%4d：RMS 实测 %.6f，理论 sqrt(n+1)/n=%.6f，1/sqrt(n)=%.6f"
          % (n, a, b, 1 / np.sqrt(n)))

# 模长保持
print("\n=== 模长保持 ===")
for n in [64, 256, 1024]:
    W = rng.normal(size=(n, n)) / np.sqrt(n)
    X = rng.normal(size=(n, 400))
    ratios = np.linalg.norm(W @ X, axis=0) / np.linalg.norm(X, axis=0)
    print("n=%4d：||Wx||/||x|| 均值 %.6f，标准差 %.6f"
          % (n, ratios.mean(), ratios.std()))

# ----------------------------------------------------------------------
# 2. 长方阵：m ≥ n 时列近似正交
# ----------------------------------------------------------------------
m, n = 256, 64
W = rng.normal(size=(m, n)) / np.sqrt(m)
E = W.T @ W - np.eye(n)
print("\n=== 长方阵 m=%d, n=%d，方差 1/m ===" % (m, n))
print("RMS(W^T W - I) = %.6f，理论 1/sqrt(m)=%.6f"
      % (np.sqrt(np.mean(E ** 2)), 1 / np.sqrt(m)))
X = rng.normal(size=(n, 400))
ratios_rect = np.linalg.norm(W @ X, axis=0) / np.linalg.norm(X, axis=0)
print("模长比均值 %.6f，标准差 %.6f" % (ratios_rect.mean(), ratios_rect.std()))

# ----------------------------------------------------------------------
# 3. ReLU 与 He 修正
# ----------------------------------------------------------------------
n = 256
W = rng.normal(size=(n, n)) / np.sqrt(n)
X = rng.normal(size=(n, 400))
Y = np.maximum(W @ X, 0)
r_relu = np.linalg.norm(Y, axis=0) / np.linalg.norm(X, axis=0)
Wh = np.sqrt(2) * W
Yh = np.maximum(Wh @ X, 0)
r_he = np.linalg.norm(Yh, axis=0) / np.linalg.norm(X, axis=0)
print("\n=== ReLU 与 He 修正 ===")
print("Xavier + ReLU：模长比 %.6f（理论 1/sqrt(2)=%.6f）"
      % (r_relu.mean(), 1 / np.sqrt(2)))
print("He（方差×2）：模长比 %.6f" % r_he.mean())

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
ax.loglog(ns, rms_meas, "o-", color="#2b6cb0", label="实测 RMS")
ax.loglog(ns, rms_theory, "--", color="#c53030",
          label="$\\sqrt{n+1}/n$")
ax.loglog(ns, 1 / np.sqrt(ns), ":", color="#2f855a", label="$1/\\sqrt{n}$")
ax.set_xlabel("维度 $n$")
ax.set_ylabel("RMS$(W^\\top W-I)$")
ax.set_title("随机矩阵以 $1/\\sqrt{n}$ 逼近正交")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

ax = axes[1]
W64 = rng.normal(size=(64, 64)) / np.sqrt(64)
X64 = rng.normal(size=(64, 1000))
r64 = np.linalg.norm(W64 @ X64, axis=0) / np.linalg.norm(X64, axis=0)
W256 = rng.normal(size=(256, 256)) / np.sqrt(256)
Xr = rng.normal(size=(256, 1000))
rr = np.linalg.norm(W256 @ Xr, axis=0) / np.linalg.norm(Xr, axis=0)
ax.hist(r64, bins=30, alpha=0.6, color="#2b6cb0", label="方阵 $64\\times64$")
ax.hist(rr, bins=30, alpha=0.6, color="#c53030", label="方阵 $256\\times256$")
ax.axvline(1.0, color="gray", ls=":", lw=1)
ax.set_xlabel("$\\|Wx\\|/\\|x\\|$")
ax.set_ylabel("频数")
ax.set_title("模长保持：期望为 1，涨落 $O(1/\\sqrt{n})$")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
ax.bar(["Xavier+ReLU", "He"], [r_relu.mean(), r_he.mean()],
       color=["#2b6cb0", "#c53030"], alpha=0.85)
ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.axhline(1 / np.sqrt(2), color="#2f855a", ls="--", lw=1,
           label="$1/\\sqrt{2}$")
ax.set_ylabel("$\\|\\mathrm{ReLU}(Wx)\\|/\\|x\\|$")
ax.set_title("ReLU 砍掉一半，He 用 $\\sqrt{2}$ 补回")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, axis="y")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_05_06_init_geometry.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_05_06_init_geometry.png")
