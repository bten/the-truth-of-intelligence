# -*- coding: utf-8 -*-
"""GELU 的两个初等函数近似：logistic 与 tanh，误差界由 min-max 唯一决定。

GELU(x) = x Phi(x)，Phi(x) = 1/2 [1 + erf(x/sqrt2)]。
两个近似分别是
    Phi(x) ~= sigmoid(lambda x),                       lambda ~= 1.7017449
    Phi(x) ~= 1/2 [1 + tanh(a (x + c x^3))],           a = sqrt(2/pi)
其中 tanh 的 c 有两个来源：局部泰勒匹配给出 c=(4-pi)/(6pi)=0.0455399，
全局 min-max（固定 a）给出 c=0.0447149。本脚本用黄金分割复现这两个数，
并给出 Phi 与 GELU 的最大绝对误差。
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
a = math.sqrt(2.0 / math.pi)
x = np.linspace(0.0, 5.0, 40001)


def phi(xx):
    return 0.5 * (1.0 + np.vectorize(math.erf)(xx / math.sqrt(2.0)))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def approx_logistic(xx, lam):
    return sigmoid(lam * xx)


def approx_tanh(xx, c):
    return 0.5 * (1.0 + np.tanh(a * (xx + c * xx ** 3)))


def max_err(fun, param, xx=x):
    return np.max(np.abs(phi(xx) - fun(xx, param)))


def golden_min(f, lo, hi, it=80):
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c1 = hi - gr * (hi - lo)
    c2 = lo + gr * (hi - lo)
    f1, f2 = f(c1), f(c2)
    for _ in range(it):
        if f1 < f2:
            hi, c2, f2 = c2, c1, f1
            c1 = hi - gr * (hi - lo)
            f1 = f(c1)
        else:
            lo, c1, f1 = c1, c2, f2
            c2 = lo + gr * (hi - lo)
            f2 = f(c2)
    return 0.5 * (lo + hi)


print("=== GELU 的两个初等近似 ===")
lam_star = golden_min(lambda p: max_err(approx_logistic, p), 1.5, 1.9)
c_global = golden_min(lambda p: max_err(approx_tanh, p), 0.03, 0.06)
c_local = (4.0 - math.pi) / (6.0 * math.pi)

print("logistic 最优 lambda=%.10f（文献 1.7017449256323682）" % lam_star)
print("tanh 局部 c=(4-pi)/(6pi)=%.10f" % c_local)
print("tanh 全局 min-max c=%.10f（文献 0.04471491123850965）" % c_global)

err_log = max_err(approx_logistic, lam_star)
err_loc = max_err(approx_tanh, c_local)
err_glob = max_err(approx_tanh, c_global)
print("Phi 最大绝对误差：logistic=%.8f  tanh(local)=%.8f  tanh(global)=%.8f"
      % (err_log, err_loc, err_glob))

x_gelu = x
gelu_err_log = np.max(np.abs(x_gelu * (phi(x_gelu) - approx_logistic(x_gelu, lam_star))))
gelu_err_glob = np.max(np.abs(x_gelu * (phi(x_gelu) - approx_tanh(x_gelu, c_global))))
print("GELU 最大绝对误差：logistic=%.8f  tanh(global)=%.8f"
      % (gelu_err_log, gelu_err_glob))

# 一阶导数：tanh 近似在 0 处精确匹配，logistic 不匹配
d_phi_0 = 1.0 / math.sqrt(2.0 * math.pi)
d_tanh_0 = 0.5 * a
d_log_0 = lam_star / 4.0
print("x=0 处导数：精确=%.8f  tanh=%.8f  logistic=%.8f"
      % (d_phi_0, d_tanh_0, d_log_0))
print("logistic 在 0 处导数的相对偏差=%.4f%%"
      % (100.0 * abs(d_log_0 - d_phi_0) / d_phi_0))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
ax.plot(x, phi(x), "k-", lw=2, label=r"$\Phi(x)$")
ax.plot(x, approx_logistic(x, lam_star), "--", lw=1.5, label="logistic")
ax.plot(x, approx_tanh(x, c_global), ":", lw=2, label="tanh")
ax.set_xlabel("x"); ax.set_ylabel(r"$\Phi(x)$")
ax.set_title("两个初等近似")
ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ax.semilogy(x, np.abs(phi(x) - approx_logistic(x, lam_star)) + 1e-16, lw=2, label="logistic")
ax.semilogy(x, np.abs(phi(x) - approx_tanh(x, c_local)) + 1e-16, lw=2, label="tanh local")
ax.semilogy(x, np.abs(phi(x) - approx_tanh(x, c_global)) + 1e-16, lw=2, label="tanh global")
ax.set_xlabel("x"); ax.set_ylabel(r"$|\Phi-\hat\Phi|$")
ax.set_title("绝对误差")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.plot(x, x * phi(x), "k-", lw=2, label="GELU")
ax.plot(x, x * approx_logistic(x, lam_star), "--", lw=1.5, label="logistic")
ax.plot(x, x * approx_tanh(x, c_global), ":", lw=2, label="tanh")
ax.set_xlabel("x"); ax.set_ylabel("GELU(x)")
ax.set_title("GELU 本身")
ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_02_gelu_approx.png"), dpi=150)
print("\n图已保存：fig_05_02_gelu_approx.png")
