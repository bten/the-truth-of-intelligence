# -*- coding: utf-8 -*-
"""EAE：自编码器 + BN + 最大熵 = 生成模型。

EAE 的目标是
    L = E||x - D(N(E(x)))||^2 - lambda H(Z),
其中 N 是不带 beta/gamma 的 BN，强迫隐变量均值 0、方差 1。
在均值 0、方差 1 的约束下，标准正态分布是唯一的最大熵分布，所以
"重构 + BN + 最大熵" 就把普通自编码器变成了生成模型。

熵本身用 k 近邻非参数估计：
    H(Z) ~= (d/n) sum_i log eps_i + log B_d + psi(n) - psi(k),
eps_i 是 z_i 到第 k 个最近邻的距离。本脚本验证该估计与高斯真值的一致性。
"""

import os
import math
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
EULER = 0.5772156649015329


def psi_int(n):
    """psi(n) = H_{n-1} - gamma，n 为正整数。"""
    return -EULER + np.sum(1.0 / np.arange(1, n))


def knn_entropy_all(Z, ks):
    """返回每个 k 的 kNN 熵估计，以及第 k 近邻距离矩阵。"""
    n, d = Z.shape
    eps = np.empty((n, len(ks)))
    for i0 in range(0, n, 256):
        block = Z[i0:i0 + 256]
        diff = block[:, None, :] - Z[None, :, :]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        rows = np.arange(block.shape[0])
        dist[rows, i0 + rows] = np.inf
        part = np.partition(dist, np.array(ks) - 1, axis=1)
        eps[i0:i0 + block.shape[0]] = part[:, np.array(ks) - 1]
    B_d = math.pi ** (d / 2.0) / math.gamma(d / 2.0 + 1.0)
    out = {}
    for j, k in enumerate(ks):
        out[k] = d * np.mean(np.log(eps[:, j])) + math.log(B_d) + psi_int(n) - psi_int(k)
    return out, eps


rng = np.random.default_rng(0)
d = 2
true_H = 0.5 * d * math.log(2 * math.pi * math.e)
print("=== EAE 的 kNN 熵估计 ===")
print("d=%d 标准正态真熵 H=%.6f" % (d, true_H))

n = 2000
Z = rng.normal(size=(n, d))
ests, eps = knn_entropy_all(Z, [1, 3, 5])
for k, v in ests.items():
    print("n=%d k=%d: H_hat=%.6f  相对误差=%.3e" % (n, k, v, abs(v - true_H) / true_H))

print("\n样本量扫描（k=1）：")
for nn in [500, 2000, 8000]:
    Zz = rng.normal(size=(nn, d))
    ee, _ = knn_entropy_all(Zz, [1])
    print("n=%5d: H_hat=%.6f  误差=%.6f" % (nn, ee[1], ee[1] - true_H))

# 均值 0、方差 1 的三种分布：高斯熵最大
H_gauss = 0.5 * d * math.log(2 * math.pi * math.e)
H_laplace = d * (1.0 + math.log(2.0 / math.sqrt(2.0)))   # 1D 方差 1 的 Laplace
H_uniform = d * math.log(2.0 * math.sqrt(3.0))           # [-sqrt3, sqrt3]
print("\n同均值同方差：高斯=%.6f  Laplace=%.6f  均匀=%.6f"
      % (H_gauss, H_laplace, H_uniform))
print("高斯 - Laplace=%.6f，高斯 - 均匀=%.6f" % (H_gauss - H_laplace, H_gauss - H_uniform))

# BN 前后：缩放会改变熵，标准化把熵拉回标准正态水平
Z_raw = 0.3 + 2.0 * rng.normal(size=(n, d))
Z_bn = (Z_raw - Z_raw.mean(0)) / Z_raw.std(0)
H_raw, _ = knn_entropy_all(Z_raw, [1])
H_bn, _ = knn_entropy_all(Z_bn, [1])
print("\nBN 前：均值=%s 标准差=%s H_hat=%.6f"
      % (np.round(Z_raw.mean(0), 4), np.round(Z_raw.std(0), 4), H_raw[1]))
print("BN 后：均值=%s 标准差=%s H_hat=%.6f"
      % (np.round(Z_bn.mean(0), 4), np.round(Z_bn.std(0), 4), H_bn[1]))
print("BN 后 H_hat 与真值差=%.9f，相对=%.4f%%"
      % (H_bn[1] - true_H, 100.0 * abs(H_bn[1] - true_H) / true_H))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
ax.scatter(Z[:800, 0], Z[:800, 1], s=5, alpha=0.5)
ax.set_aspect("equal")
ax.set_title("标准正态样本（d=2）")
ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$")

ax = axes[1]
ns = [500, 1000, 2000, 4000, 8000]
vals_by_k = {1: [], 3: [], 5: []}
for nn in ns:
    Zz = rng.normal(size=(nn, d))
    ee, _ = knn_entropy_all(Zz, [1, 3, 5])
    for k in vals_by_k:
        vals_by_k[k].append(ee[k])
for k in [1, 3, 5]:
    ax.plot(ns, vals_by_k[k], "o-", lw=2, label="k=%d" % k)
ax.axhline(true_H, color="k", ls="--", lw=1.5, label="真值")
ax.set_xscale("log")
ax.set_xlabel("样本数 n")
ax.set_ylabel(r"$\hat H$")
ax.set_title("kNN 熵估计收敛")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[2]
names = ["Gaussian", "Laplace", "Uniform"]
vals = [H_gauss, H_laplace, H_uniform]
bars = ax.bar(names, vals, color=["C0", "C1", "C2"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, "%.4f" % v,
            ha="center", fontsize=9)
ax.set_ylabel("微分熵")
ax.set_title("均值 0、方差 1：高斯熵最大")
ax.set_ylim(0, max(vals) * 1.15)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_10_eae.png"), dpi=150)
print("\n图已保存：fig_05_10_eae.png")
