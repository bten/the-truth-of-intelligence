# -*- coding: utf-8 -*-
"""
LRU：Google 的线性 RNN——对角化、圆环初始化与状态的量纲
参考：苏剑林《Google新作试图“复活”RNN：RNN能否再次辉煌？》
      https://spaces.ac.cn/archives/9554

四个数值事实：
  1) 线性 RNN x_t = Λ x_{t-1} + u_t 有闭式解 x_t = sum Λ^{t-k} u_k，可并行计算；
  2) 状态模长的稳态放大率为 1/sqrt(1-r^2)，r=0.9 时约 2.29，r=0.999 时约 22.4；
  3) Glorot 初始化矩阵的特征值近似均匀落在单位圆盘内，半径偏小；
  4) 改为圆环 [0.9, 0.999] 采样后，特征值半径集中在接近 1 的位置，记忆更长。

运行：python ch11_rnn_revival.py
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

rng = np.random.default_rng(0)


def linear_rnn_serial(lam, u):
    x = np.zeros(len(u), dtype=complex)
    prev = 0j
    for t in range(len(u)):
        prev = lam * prev + u[t]
        x[t] = prev
    return x


def linear_rnn_parallel(lam, u):
    """x_t = sum_{k<=t} lam^{t-k} u_k，用前缀和形式并行计算"""
    T = len(u)
    powers = lam ** np.arange(T)
    v = u / powers                       # v_k = u_k / lam^k
    return powers * np.cumsum(v)


# ---------- 1. 并行与串行等价 ----------
T = 64
lam = 0.95 * np.exp(1j * 0.3)
u = (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
xs = linear_rnn_serial(lam, u)
xp = linear_rnn_parallel(lam, u)
print("=== 闭式解与串行递推（T=%d）===" % T)
print("最大绝对偏差 = %.3e" % np.abs(xs - xp).max())

# ---------- 2. 状态模长的稳态 ----------
print("\n=== 状态模长的稳态放大率（T=20000，取后 5000 步、3 次平均）===")
std_meas, std_theory, rs = [], [], [0.5, 0.7, 0.9, 0.99, 0.999]
for r in rs:
    vals = []
    for _ in range(3):
        us = (rng.standard_normal(20000) + 1j * rng.standard_normal(20000)) / np.sqrt(2)
        x = linear_rnn_serial(r * np.exp(1j * 0.4), us)
        vals.append(np.mean(np.abs(x[15000:]) ** 2))
    std_meas.append(np.sqrt(np.mean(vals)))
    std_theory.append(1 / np.sqrt(1 - r ** 2))
    print("r = %.3f: 实测 ||x|| = %.4f, 理论 1/sqrt(1-r^2) = %.4f"
          % (r, std_meas[-1], std_theory[-1]))

# ---------- 3. 初始化：单位圆盘 vs 圆环 ----------
d = 256
A = rng.standard_normal((d, d)) / np.sqrt(d)          # Glorot
rad_disk = np.abs(np.linalg.eigvals(A))

r_min, r_max = 0.9, 0.999
theta = rng.uniform(0, 2 * np.pi, d)
r2 = rng.uniform(r_min ** 2, r_max ** 2, d)
rad_ring = np.sqrt(r2)
print("\n=== 特征值半径统计（d=%d）===" % d)
print("Glorot 单位圆盘：均值 = %.4f, 中位数 = %.4f, 90%% 分位 = %.4f"
      % (rad_disk.mean(), np.median(rad_disk), np.quantile(rad_disk, 0.9)))
print("圆环 [0.9,0.999]：均值 = %.4f, 中位数 = %.4f, 90%% 分位 = %.4f"
      % (rad_ring.mean(), np.median(rad_ring), np.quantile(rad_ring, 0.9)))
print("圆环方案的记忆长度 1/(1-r)：r=0.9 时 %.1f 步，r=0.999 时 %.0f 步"
      % (1 / 0.1, 1 / 0.001))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
rr = np.linspace(0.3, 0.9999, 200)
axes[0].plot(rr, 1 / np.sqrt(1 - rr ** 2), "b-", label="理论 1/sqrt(1-r^2)")
axes[0].plot(rs, std_meas, "ro", ms=7, label="实测")
axes[0].set_xlabel("谱半径 r")
axes[0].set_ylabel("状态模长放大率")
axes[0].set_title("r 越接近 1，状态越容易膨胀")
axes[0].set_ylim(0, 25)
axes[0].grid(alpha=0.3)
axes[0].legend()

bins = np.linspace(0, 1.05, 42)
axes[1].hist(rad_disk, bins=bins, alpha=0.6, label="Glorot 单位圆盘", color="tab:orange")
axes[1].hist(rad_ring, bins=bins, alpha=0.6, label="圆环 [0.9, 0.999]", color="tab:blue")
axes[1].set_xlabel("特征值半径 |lambda|")
axes[1].set_ylabel("个数")
axes[1].set_title("初始化决定了记忆长度")
axes[1].grid(alpha=0.3)
axes[1].legend()
axes[1].set_xlim(0, 1.02)

plt.tight_layout()
plt.savefig("fig_07_11_rnn_revival.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_11_rnn_revival.png")
