# -*- coding: utf-8 -*-
"""
RNN 的梯度也是一个 RNN：消失/爆炸为什么几乎必然
参考：苏剑林《也来谈谈RNN的梯度消失/爆炸问题》
      https://spaces.ac.cn/archives/7888

对 h_t = f(x_t, h_{t-1}; theta)，
    dh_t/dtheta = J_t dh_{t-1}/dtheta + dh_t/dtheta|_direct,
    J_t = d h_t / d h_{t-1}
展开后，第 k 步的梯度要乘上 prod_{j=k+1}^t J_j。只要 |J| 一致小于 1
或大于 1，长程乘积就必然趋于 0 或无穷；一致等于 1 需要极精巧的设计。
脚本对比：
  1) 线性 RNN 的 U^T：消失/爆炸的指数律；
  2) tanh 简单 RNN 的 J=(1-h^2)U 有界，relu 的 J=U 无界；
  3) LSTM/GRU 的主导项 f_t 或 1-z_t 如何把梯度锁在 (0,1)。
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = 100
print("=== 线性 RNN：h_t = U h_{t-1}，梯度乘积 = U^T ===")
for U in [0.9, 1.0, 1.1]:
    print("U=%.1f, T=%d: |U^T| = %.6e" % (U, T, abs(U) ** T))

# tanh 简单 RNN 的梯度轨迹
print("\n=== tanh 简单 RNN：J_t = (1-h_t^2) U，h_0=0.5, x=0 ===")
tanh_curves = {}
for U in [0.9, 1.1, 1.5]:
    h = 0.5
    prod = 1.0
    curve = []
    for t in range(T):
        h = math.tanh(U * h)
        prod *= (1 - h * h) * U
        curve.append(abs(prod))
    tanh_curves[U] = curve
    print("U=%.1f: h_T=%.6f, |grad product|=%.6e" % (U, h, abs(prod)))

# 固定 h_{t-1}=a，J 作为 U 的函数的上界
z = np.linspace(0, 6, 400001)
C = float(np.max(z * (1 - np.tanh(z) ** 2)))
print("\n常数 C = max_z z(1-tanh^2 z) = %.6f" % C)
for a in [0.5, 1.0]:
    Us = np.linspace(-10, 10, 400001)
    J = np.abs((1 - np.tanh(a * Us) ** 2) * Us)
    print("a=%.1f: max_U |J| = %.6f；理论 C/|a| = %.6f" % (a, J.max(), C / abs(a)))

# relu 的无界性
for Umax in [2.0, 5.0, 10.0]:
    print("relu，U in [-%.0f, %.0f]: max |J| = %.1f（随 U 线性增长）" % (Umax, Umax, Umax))

# LSTM / GRU 的主导项
print("\n=== LSTM 遗忘门 / GRU 更新门：主导项的 T 次幂 ===")
for f in [0.95, 0.5]:
    print("f=%.2f: f^%d = %.6e" % (f, T, f ** T))
for zt in [0.05, 0.5]:
    print("GRU z=%.2f: (1-z)^%d = %.6e" % (zt, T, (1 - zt) ** T))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

tt = np.arange(1, T + 1)
for U, color in [(0.9, "#4c78a8"), (1.0, "#666666"), (1.1, "#c33")]:
    axes[0].semilogy(tt, np.maximum(np.abs(U) ** tt, 1e-300), lw=1.5,
                     color=color, label="linear RNN, U=%.1f" % U)
axes[0].semilogy(tt, np.maximum(tanh_curves[1.1], 1e-300), "--", lw=1.5,
                 color="#54a24b", label="tanh RNN, U=1.1")
axes[0].axhline(1.0, color="gray", ls=":", lw=1)
axes[0].set_xlabel("time step T")
axes[0].set_ylabel(r"$|\partial h_T/\partial h_0|$")
axes[0].set_title("linear RNN: U^T; tanh keeps it bounded")
axes[0].set_ylim(1e-12, 1e6)
axes[0].grid(alpha=0.3, which="both")
axes[0].legend(fontsize=8)

Us = np.linspace(-6, 6, 1201)
for a, color in [(0.5, "#4c78a8"), (1.0, "#f58518")]:
    axes[1].plot(Us, np.abs((1 - np.tanh(a * Us) ** 2) * Us), lw=1.5,
                 color=color, label=r"tanh, $h_{t-1}=%.1f$" % a)
axes[1].plot(Us, np.abs(Us), "--", lw=1.5, color="#c33", label="relu: |J| = |U|")
axes[1].axhline(1.0, color="gray", ls=":", lw=1)
axes[1].set_xlabel("U")
axes[1].set_ylabel(r"$|J|=|\partial h_t/\partial h_{t-1}|$")
axes[1].set_title(r"tanh: bounded by $C/|h_{t-1}|$; relu: unbounded")
axes[1].set_ylim(0, 6)
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_11_rnn_gradient.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_11_rnn_gradient.png")
