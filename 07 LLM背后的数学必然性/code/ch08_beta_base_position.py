# -*- coding: utf-8 -*-
"""
把 β 进制位置进行到底：混合进制分摊外推压力
  - 统一放大（NTK-fixed）是"平摊"，但相对位置分布不均匀，高位训练不足；
  - 混合进制令 λ1...λm = exp(a m^b)，约束 a (d/2)^b = log k；
  - b=0 退化为 PI，b=1 退化为 NTK-fixed，b=0.625 为实验最优。

参考：苏剑林《Transformer升级之路：11、将β进制位置进行到底》
      https://spaces.ac.cn/archives/9706

运行：python ch08_beta_base_position.py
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
nd = d // 2
beta = 10000.0 ** (2.0 / d)
mm = np.arange(1, nd + 1)
k = 8.0

print("=== 混合进制的约束 ===")
print(f"beta = {beta:.6f}，d/2 = {nd}，目标扩展倍数 k = {k:.0f}")

print(f"\n{'b':>7} {'a':>9} {'L_1':>8} {'L_8':>8} {'L_64':>8}")
for b in (0.0, 0.625, 1.0):
    a = np.log(k) / nd ** b
    L = np.exp(a * mm ** b)
    print(f"{b:>7.3f} {a:>9.5f} {L[0]:>8.4f} {L[7]:>8.4f} {L[-1]:>8.4f}")

# 每位实际使用的放大因子
print("\n=== 每一位的放大因子 λ_m = L_m / L_(m-1) ===")
print(f"{'b':>7} {'m=1':>8} {'m=8':>8} {'m=64':>8}")
for b in (0.0, 0.625, 1.0):
    a = np.log(k) / nd ** b
    L = np.exp(a * mm ** b)
    L0 = np.concatenate([[1.0], L[:-1]])
    lam = L / L0
    print(f"{b:>7.3f} {lam[0]:>8.4f} {lam[7]:>8.4f} {lam[-1]:>8.4f}")
print("b=0：累计 L_m 恒为 8（PI）；b=1：λ 恒为 1.033（NTK-fixed）；"
      "b=0.625：高频位多摊、低频位少摊")

# 总容量与最大位置
print("\n=== 容量 ===")
for b in (0.0, 0.625, 1.0):
    a = np.log(k) / nd ** b
    L = np.exp(a * mm ** b)
    cap = beta ** nd * L[-1]
    print(f"b={b:.3f}: 容量 beta^(d/2) * L_(d/2) = {cap:.0f}")

# 每个频率在整个训练长度上走过的圈数（衡量"训练是否充分"）
N = 512
print("\n=== 训练长度 N=512 的覆盖圈数（最低频）===")
for b in (0.0, 0.625, 1.0):
    a = np.log(k) / nd ** b
    L = np.exp(a * mm ** b)
    theta_min = beta ** (-(nd - 1)) / L[-1]
    print(f"b={b:.3f}: 最低频相位 {theta_min:.3e}，圈数 {theta_min * N / (2*np.pi):.5f}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
for b, style in ((0.0, ":"), (0.625, "-"), (1.0, "--")):
    a = np.log(k) / nd ** b
    L = np.exp(a * mm ** b)
    ax.plot(mm, L, style, lw=1.6, label=f"$b={b}$")
ax.set_xlabel("位数 $m$（从高频到低频）")
ax.set_ylabel(r"累计放大因子 $\lambda_1\cdots\lambda_m$")
ax.set_title("三种分摊方式的累计曲线（终点都是 $k=8$）")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
for b, style in ((0.0, ":"), (0.625, "-"), (1.0, "--")):
    a = np.log(k) / nd ** b
    L = np.exp(a * mm ** b)
    lam = L / np.concatenate([[1.0], L[:-1]])
    ax.semilogy(mm, lam, style, lw=1.6, label=f"$b={b}$")
ax.set_xlabel("位数 $m$")
ax.set_ylabel(r"每位的 $\lambda_m$")
ax.set_title("$b=0.625$：高频位多摊、低频位少摊")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_08_beta_base_position.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_beta_base_position.png")
