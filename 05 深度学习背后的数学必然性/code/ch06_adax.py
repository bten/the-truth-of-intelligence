# -*- coding: utf-8 -*-
"""AdaX 的长期记忆：为什么二阶矩的指数衰减系数必须满足 beta(1)=0、beta(inf)=1。

Adam 的二阶矩 v_t = beta2 v_{t-1} + (1-beta2) g_t^2 在偏差校正后等价于
    vhat_t = beta_hat_t vhat_{t-1} + (1-beta_hat_t) g_t^2,
    beta_hat_t = beta2 (1 - beta2^{t-1}) / (1 - beta2^t) -> beta2 < 1.
AdaX 改用 v_t = (1+beta2) v_{t-1} + beta2 g_t^2，并除以 ((1+beta2)^t - 1)，
其有效衰减系数为
    beta_hat_t = 1 - beta2 / ((1+beta2)^t - 1) -> 1.
于是 t=1 时两者都从 0 开始，t->inf 时 Adam 的记忆长度饱和在 1/(1-beta2)，
AdaX 的记忆长度却按 (1+beta2)^t/beta2 指数增长——这就是 "Exponential Long Term Memory"。
"""

import os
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
beta_a = 1e-4      # AdaX 默认 beta2
beta_m = 0.999     # Adam 默认 beta2
T = 12000
t = np.arange(1, T + 1)


def beta_adax(tt):
    return np.maximum(0.0, 1.0 - beta_a / ((1.0 + beta_a) ** tt - 1.0))


def beta_adam(tt):
    return beta_m * (1.0 - beta_m ** (tt - 1)) / (1.0 - beta_m ** tt)


ba = beta_adax(t)
bm = beta_adam(t)
mem_a = 1.0 / (1.0 - ba)
mem_m = 1.0 / (1.0 - bm)

print("=== AdaX 与 Adam 的有效二阶矩衰减系数 ===")
for tt in [1, 10, 100, 1000, 5000, 10000]:
    print("t=%5d  beta_hat AdaX=%.10f  Adam=%.10f  记忆长度 AdaX=%.2f  Adam=%.2f"
          % (tt, ba[tt - 1], bm[tt - 1], mem_a[tt - 1], mem_m[tt - 1]))

# ----------------------------------------------------------------------
# 常数梯度：归一化后的二阶矩应当恒为 1，验证不会指数爆炸
# ----------------------------------------------------------------------
def run_hatv(g2, kind):
    b = beta_a if kind == "adax" else beta_m
    v = 0.0
    D = 0.0          # (1+beta2)^t - 1
    p = 1.0          # beta2^t
    hats = np.empty(len(g2))
    for i, g in enumerate(g2):
        if kind == "adax":
            D = (1.0 + b) * D + b
            v = (1.0 + b) * v + b * g
            hats[i] = v / D
        else:
            p *= b
            v = b * v + (1.0 - b) * g
            hats[i] = v / (1.0 - p)
    return hats


g_const = np.ones(T)
h_const_a = run_hatv(g_const, "adax")
h_const_m = run_hatv(g_const, "adam")
print("\n常数梯度 g=1：max|vhat-1| AdaX=%.3e  Adam=%.3e"
      % (np.max(np.abs(h_const_a - 1.0)), np.max(np.abs(h_const_m - 1.0))))

# 梯度按 0.99^t 衰减：AdaX 的记忆更长，vhat 保留更多历史
g_decay = 0.99 ** np.arange(T)
h_decay_a = run_hatv(g_decay ** 2, "adax")
h_decay_m = run_hatv(g_decay ** 2, "adam")
print("衰减梯度 g_t=0.99^t：末步 vhat AdaX=%.6e  Adam=%.6e；有效步长比 AdaX/Adam=%.6e"
      % (h_decay_a[-1], h_decay_m[-1],
         (g_decay[-1] / np.sqrt(h_decay_a[-1])) / (g_decay[-1] / np.sqrt(h_decay_m[-1]))))

# ----------------------------------------------------------------------
# 递推与闭式加权平均的等价性（取 t=1000）
# ----------------------------------------------------------------------
tt = 1000
k = np.arange(tt)
w = beta_a * (1.0 + beta_a) ** (tt - 1 - k)
direct = np.sum(w * g_decay[:tt] ** 2) / ((1.0 + beta_a) ** tt - 1.0)
print("t=1000 递推 vhat=%.12f  闭式加权=%.12f  差=%.3e"
      % (h_decay_a[tt - 1], direct, abs(h_decay_a[tt - 1] - direct)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
ax.semilogx(t, ba, label=r"AdaX: $1-\beta_2/((1+\beta_2)^t-1)$", lw=2)
ax.semilogx(t, bm, label=r"Adam: $\beta_2(1-\beta_2^{t-1})/(1-\beta_2^t)$", lw=2)
ax.axhline(1.0, color="gray", ls="--", lw=1)
ax.set_xlabel("步数 t")
ax.set_ylabel(r"$\hat\beta_{2,t}$")
ax.set_title("有效二阶矩衰减系数")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.loglog(t, mem_a, label="AdaX", lw=2)
ax.loglog(t, mem_m, label="Adam", lw=2)
ax.set_xlabel("步数 t")
ax.set_ylabel(r"$1/(1-\hat\beta_{2,t})$")
ax.set_title("有效记忆长度")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.semilogx(t, h_decay_a, label="AdaX", lw=2)
ax.semilogx(t, h_decay_m, label="Adam", lw=2)
ax.set_xlabel("步数 t")
ax.set_ylabel(r"$\hat v_t$（$g_t=0.99^t$）")
ax.set_title("梯度衰减时的二阶矩")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_06_adax.png"), dpi=150)
print("\n图已保存：fig_05_06_adax.png")
