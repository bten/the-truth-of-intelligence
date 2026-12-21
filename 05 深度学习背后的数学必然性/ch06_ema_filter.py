# -*- coding: utf-8 -*-
"""
权重滑动平均(EMA)：振荡轨迹的低通投影
Θ_{n+1}=αΘ_n+(1-α)θ_{n+1}
解析它的频率响应、相位滞后、初始化偏差与白噪声方差，
并作用到 Dirac GAN 的周期轨道上。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
rng = np.random.RandomState(3)

N = 60000
w = 0.025            # 每步相位：ω=0.5/时间单位，步长 0.05
A = 0.616441         # Dirac GAN 的轨道半径 sqrt(|L|)


def ema(x, alpha, theta0=0.0):
    out = np.empty_like(x)
    out[0] = theta0
    for i in range(1, len(x)):
        out[i] = alpha * out[i - 1] + (1 - alpha) * x[i]
    return out


def gain_theory(alpha, w):
    return (1 - alpha) / np.sqrt(1 - 2 * alpha * np.cos(w) + alpha ** 2)


def lag_theory(alpha, w):
    return np.arctan2(alpha * np.sin(w), 1 - alpha * np.cos(w)) / w


def fit_sin(y, w, n0):
    t = np.arange(n0, len(y))
    X = np.stack([np.cos(w * t), np.sin(w * t)], axis=1)
    coef, *_ = np.linalg.lstsq(X, y[n0:], rcond=None)
    amp = np.hypot(coef[0], coef[1])
    phase = np.arctan2(coef[1], coef[0])
    return amp, phase


n = np.arange(N)
sig = A * np.stack([np.cos(w * n), np.sin(w * n)], axis=1)

rows = []
for alpha in (0.9, 0.99, 0.999):
    e = ema(sig, alpha)
    n0 = 30000
    amp_meas = np.linalg.norm(e[n0:], axis=1).mean()
    _, ph_s = fit_sin(sig[:, 0], w, n0)
    _, ph_e = fit_sin(e[:, 0], w, n0)
    lag_meas = ((ph_s - ph_e + np.pi) % (2 * np.pi) - np.pi) / w
    noise = rng.randn(200000)
    en = ema(noise, alpha)
    rows.append(dict(alpha=alpha, gain_meas=amp_meas / A,
                     gain_th=gain_theory(alpha, w),
                     lag_meas=abs(lag_meas), lag_th=lag_theory(alpha, w),
                     var_ratio=en[100000:].var() / noise[100000:].var(),
                     bias=alpha ** 1000))

print("=== EMA 的频率响应 (每步相位 ω=%.3f) ===" % w)
for r in rows:
    print("alpha=%.3f gain: %.6f (theory %.6f)  lag: %.3f steps (theory %.3f)  "
          "white-var ratio: %.6f (theory %.6f)  alpha^1000: %.3e" %
          (r["alpha"], r["gain_meas"], r["gain_th"], r["lag_meas"], r["lag_th"],
           r["var_ratio"], (1 - r["alpha"]) / (1 + r["alpha"]), r["bias"]))
print("有效窗口 1/(1-alpha): 10.0 / 100.0 / 1000.0")
print("GAN 轨道半径 %.6f -> EMA 残差: %.6f / %.6f / %.6f" %
      (A, A * rows[0]["gain_meas"], A * rows[1]["gain_meas"], A * rows[2]["gain_meas"]))

# 初始化偏差：从 Θ0=0 与 Θ0=θ0 出发的差
alpha = 0.999
e0 = ema(sig, alpha, theta0=0.0)
e1 = ema(sig, alpha, theta0=sig[0, 0])
diff = np.abs(e0[:, 0] - e1[:, 0])
print("初始化偏差 |Θ_n(0)-Θ_n(θ0)| 在 n=1000: %.6e, n=5000: %.6e" %
      (diff[1000], diff[5000]))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

ax = axes[0]
show = slice(20000, 21000)
ax.plot(n[show], sig[show, 0], lw=1.0, label=r"$\theta_n$")
for r, col in zip(rows, ["C0", "C1", "C2"]):
    e = ema(sig, r["alpha"])
    ax.plot(n[show], e[show, 0], lw=1.2, label="EMA a=%.3f" % r["alpha"], color=col)
ax.set_xlabel("iteration"); ax.set_ylabel(r"$\theta_{n,1}$")
ax.set_title("EMA 是低通滤波器：幅度与相位"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
alphas = np.linspace(0.8, 0.9999, 200)
ax.loglog(1 - alphas, gain_theory(alphas, w), "k-", label="theory")
ax.loglog([1 - r["alpha"] for r in rows], [r["gain_meas"] for r in rows], "ro", label="measured")
ax.set_xlabel(r"$1-\alpha$"); ax.set_ylabel("gain at ω")
ax.set_title(r"振荡增益 $|H(\omega)|$"); ax.legend(); ax.grid(alpha=0.3, which="both")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))

ax = axes[2]
ns = np.arange(1, 5001)
for r, col in zip(rows, ["C0", "C1", "C2"]):
    ax.semilogy(ns, r["alpha"] ** ns, color=col, label="a=%.3f" % r["alpha"])
ax.set_xlabel("iteration n"); ax.set_ylabel(r"$\alpha^n$")
ax.set_title("初始化偏差的衰减"); ax.legend(); ax.grid(alpha=0.3, which="both")
ax.set_ylim(1e-6, 2.0)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))

plt.tight_layout()
plt.savefig("fig_05_06_ema_filter.png", dpi=150)
print("saved fig_05_06_ema_filter.png")
