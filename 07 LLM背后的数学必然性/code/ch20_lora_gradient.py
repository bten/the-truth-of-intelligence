# -*- coding: utf-8 -*-
"""
梯度视角下的 LoRA：两种实现的代价、增量展开与加性变体
参考：苏剑林《梯度视角下的LoRA：简介、分析、猜测及推广》
      https://spaces.ac.cn/archives/9590

四个数值事实：
  1) 实现 (3) 的梯度公式与 (2) 数学等价，但乘法量从 n*m*(b+2r) 降到 4*b*n*r；
  2) 单步 SGD 的增量 AB 展开后，主项是 -eta*(G B^T B + A A^T G)，误差为 O(eta^2)；
  3) 随机投影 u u^T、v^T v 的期望是单位阵，故随机初始化 LoRA 平均等价于满秩 SGD；
  4) 加性变体 W0 + A 1 + 1 B 用同样参数可达到秩 2，而乘性 LoRA 只能是秩 1（r=1）。

运行：python ch20_lora_gradient.py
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

b, n, m, r = 32, 256, 256, 8
X = rng.standard_normal((b, n)) / np.sqrt(n)
W0 = rng.standard_normal((n, m)) / np.sqrt(n)
A = rng.standard_normal((n, r)) / np.sqrt(n)
B = rng.standard_normal((r, m)) / np.sqrt(r)
G = rng.standard_normal((b, m))                       # dL/dY

# ---------- 1. 两种实现的梯度 ----------
dW = X.T @ G
dA2, dB2 = dW @ B.T, A.T @ dW                         # 实现 (2)：先算完整 dW
Z = X @ A
dZ = G @ B.T
dA3, dB3 = X.T @ dZ, Z.T @ G                          # 实现 (3)：低秩通路
print("=== 两种实现的梯度一致性 ===")
print("dA 最大偏差 = %.3e，dB 最大偏差 = %.3e"
      % (np.abs(dA2 - dA3).max(), np.abs(dB2 - dB3).max()))

flops2 = n * m * (b + 2 * r)
flops3 = 2 * b * n * r + 2 * b * m * r
print("乘法次数：实现(2) = %d，实现(3) = %d，比值 = %.2f 倍"
      % (flops2, flops3, flops2 / flops3))

# ---------- 2. 单步增量的展开 ----------
eta = 1e-3
A1 = A - eta * (dW @ B.T)
B1 = B - eta * (A.T @ dW)
delta_true = A1 @ B1 - A @ B
delta_lin = -eta * (dW @ B.T @ B + A @ (A.T @ dW))
err = np.abs(delta_true - delta_lin).max() / np.abs(delta_true).max()
print("\n=== 单步增量的主项与误差（eta=%.0e）===" % eta)
print("||delta_true - delta_lin||_max / ||delta_true||_max = %.3e" % err)

print("\n=== 误差随学习率的阶数 ===")
etas = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
errs = []
for e in etas:
    At = A - e * (dW @ B.T)
    Bt = B - e * (A.T @ dW)
    dt = At @ Bt - A @ B
    dl = -e * (dW @ B.T @ B + A @ (A.T @ dW))
    errs.append(np.abs(dt - dl).max() / np.abs(dt).max())
    print("eta = %.0e: 相对误差 = %.3e" % (e, errs[-1]))
slope = np.polyfit(np.log(etas), np.log(errs), 1)[0]
print("拟合斜率 = %.3f（理论 1，即误差 O(eta)）" % slope)

# ---------- 3. 随机投影的期望 ----------
N = 20000
U = rng.standard_normal((N, m))
V = rng.standard_normal((N, n))
Eu = U.T @ U / N
Ev = V.T @ V / N
print("\n=== 随机投影的期望（%d 次采样）===" % N)
print("||E[uu^T] - I||_max = %.4f, ||E[v^T v] - I||_max = %.4f"
      % (np.abs(Eu - np.eye(m)).max(), np.abs(Ev - np.eye(n)).max()))

# ---------- 4. 加性变体 ----------
a = rng.standard_normal((n, 1))
bb = rng.standard_normal((1, m))
W_add = W0 + a @ np.ones((1, m)) + np.ones((n, 1)) @ bb
W_mul = W0 + rng.standard_normal((n, 1)) @ rng.standard_normal((1, m))
print("\n=== r=1 时的秩 ===")
print("乘性 LoRA 的增量秩 = %d，加性变体的增量秩 = %d"
      % (np.linalg.matrix_rank(W_mul - W0), np.linalg.matrix_rank(W_add - W0)))
print("加性变体的梯度：行和 = %.4f，列和 = %.4f（应对应 dW 的行/列求和）"
      % ((dW @ np.ones((m, 1)))[0, 0], (np.ones((1, n)) @ dW)[0, 0]))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].bar(["实现 (2)\n先算完整 dW", "实现 (3)\n低秩通路"], [flops2, flops3],
            color=["tab:red", "tab:blue"])
axes[0].text(0, flops2 * 1.02, "%.2fM" % (flops2 / 1e6), ha="center")
axes[0].text(1, flops3 * 1.02, "%.2fM" % (flops3 / 1e6), ha="center")
axes[0].set_ylabel("乘法次数")
axes[0].set_title("LoRA 的代价取决于实现方式")
axes[0].set_ylim(0, flops2 * 1.2)
axes[0].grid(alpha=0.3, axis="y")

axes[1].loglog(etas, errs, "o-", label="实测相对误差")
axes[1].loglog(etas, errs[0] * (etas / etas[0]), "r--", label="O(eta) 参考线")
axes[1].set_xlabel("学习率 eta")
axes[1].set_ylabel("一阶展开的相对误差")
axes[1].set_title("增量展开误差是二阶小量")
axes[1].grid(alpha=0.3, which="both")
axes[1].legend()

from matplotlib.ticker import FuncFormatter, NullFormatter
axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
axes[1].xaxis.set_minor_formatter(NullFormatter())
axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
axes[1].yaxis.set_minor_formatter(NullFormatter())

plt.tight_layout()
plt.savefig("fig_07_20_lora_gradient.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_20_lora_gradient.png")
