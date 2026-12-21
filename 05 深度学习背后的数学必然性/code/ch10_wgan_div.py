# -*- coding: utf-8 -*-
"""WGAN-div：梯度惩罚的对偶为什么给出散度——Poisson 方程与 p 范数势。

对应小节：10.69 前沿进展：WGAN-div——梯度惩罚的对偶与 Poisson 方程

W 散度定义为
    W_{k,p}[p,q] = max_T E_p[T] - E_q[T] - k E_r[||grad T||^p]。
对 p=2，变分给出
    -2k div(r grad T) = p - q，
一维且 r 为 [-L,L] 上均匀分布时 T'(x) = -(F_p(x)-F_q(x))/(2kr)，
代回得
    W_{2,2} = k E_r[T'^2] = (L/(2k)) * integral (F_p-F_q)^2 dx，
即 Cramér–von Mises 型的真散度（一般 p 为 k(p-1)E_r[||grad T||^p]）。相比之下，
WGAN-GP 的 (||grad T||-1)^2 把最优势钉在 |T'|=1 的壳上，
与 Poisson 解的形状不一致。

运行：python ch10_wgan_div.py
"""
import numpy as np
import math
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

L = 10.0
N = 6001
x = np.linspace(-L, L, N)
dx = x[1] - x[0]
erf = np.vectorize(math.erf)

def cdf(mu, sigma):
    return 0.5 * (1.0 + erf((x - mu) / (sigma * np.sqrt(2.0))))

def density(mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

r_uniform = np.full_like(x, 1.0 / (2 * L))
deltas = [0.0, 1.0, 2.0, 4.0]
results = {}
for delta in deltas:
    Fp, Fq = cdf(0.0, 1.0), cdf(delta, 1.0)
    Df = Fp - Fq
    W1 = np.trapezoid(np.abs(Df), x)
    cvm = np.trapezoid(Df ** 2, x)
    k = 1.0
    D_closed = (L / (2 * k)) * cvm
    Tp = -L * Df / k                     # 由 Poisson 方程解出
    D_quad = k * np.trapezoid(r_uniform * Tp ** 2, x)
    T = np.concatenate([[0.0], np.cumsum(0.5 * (Tp[1:] + Tp[:-1]) * dx)])
    T -= np.trapezoid(density(0.0, 1.0) * T, x)   # 平移不影响差值
    linear = (np.trapezoid(density(0.0, 1.0) * T, x)
              - np.trapezoid(density(delta, 1.0) * T, x))
    penalty = k * np.trapezoid(r_uniform * Tp ** 2, x)
    D_variational = linear - penalty
    results[delta] = dict(D=D_closed, D_quad=D_quad, W1=W1, cvm=cvm,
                          Tp=Tp, Df=Df, D_var=D_variational,
                          mean_abs_Tp=float(np.mean(np.abs(Tp))),
                          rms_sign=float(np.sqrt(np.mean((Tp - np.sign(Tp)) ** 2))))

# k 缩放：散度应与 k 成反比
k_list = [0.5, 1.0, 2.0]
k_scaling = []
Fp, Fq = cdf(0.0, 1.0), cdf(1.0, 1.0)
for k in k_list:
    Dk = (L / (2 * k)) * np.trapezoid((Fp - Fq) ** 2, x)
    k_scaling.append((k, Dk, Dk * k))
k_scaling = np.array(k_scaling)

print("=== Poisson 解与三种写法的一致性 ===")
for delta in [1.0, 2.0, 4.0]:
    res = results[delta]
    rel = abs(res["D_var"] - res["D"]) / res["D"]
    print("delta=%.0f：闭式 D=%.6f，kE[T'^2]=%.6f，变分线性项-惩罚=%.6f（相对差 %.2e），W1=%.6f"
          % (delta, res["D"], res["D_quad"], res["D_var"], rel, res["W1"]))
print("p=q（delta=0）：D=%.3e" % results[0.0]["D"])
print("=== k 只是逆缩放 ===")
for k, Dk, kD in k_scaling:
    print("k=%.1f：D=%.6f，k*D=%.6f" % (k, Dk, kD))
print("=== 与 target-1 惩罚的形状差异 ===")
for delta in [1.0, 2.0, 4.0]:
    res = results[delta]
    print("delta=%.0f：max|T'|=%.4f，mean|T'|=%.4f，RMS(T'-sign(T'))=%.4f"
          % (delta, np.abs(res["Tp"]).max(), res["mean_abs_Tp"], res["rms_sign"]))
print("D 随 delta：%.6f / %.6f / %.6f（delta=1/2/4）"
      % (results[1.0]["D"], results[2.0]["D"], results[4.0]["D"]))

# ---------------- 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
for delta, color in zip([1.0, 2.0, 4.0], ["#4c72b0", "#dd8452", "#55a868"]):
    ax.plot(x, results[delta]["Df"], color=color, lw=1.5, label="$\\delta=%.0f$" % delta)
ax.set_xlabel("$x$")
ax.set_ylabel("$F_p(x)-F_q(x)$")
ax.set_title("Poisson 源项由 CDF 差给出")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
for delta, color in zip([1.0, 2.0, 4.0], ["#4c72b0", "#dd8452", "#55a868"]):
    ax.plot(x, results[delta]["Tp"], color=color, lw=1.5, label="$\\delta=%.0f$" % delta)
ax.axhline(1.0, ls=":", color="gray")
ax.axhline(-1.0, ls=":", color="gray")
ax.set_xlabel("$x$")
ax.set_ylabel("$T'(x)$")
ax.set_title("W 散度的最优势 vs $\\pm1$ 的 target-1 壳")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ds = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
Dvals, W1vals = [], []
for d in ds:
    Fp, Fq = cdf(0.0, 1.0), cdf(d, 1.0)
    Dvals.append(L * np.trapezoid((Fp - Fq) ** 2, x))
    W1vals.append(np.trapezoid(np.abs(Fp - Fq), x))
ax.plot(ds, Dvals, "o-", label="W 散度（$k=1$）")
ax.plot(ds, np.array(W1vals) ** 2, "s--", label="$W_1^2$")
ax.set_xlabel("均值平移 $\\delta$")
ax.set_ylabel("散度值")
ax.set_title("W 散度随分离单调增，且在 0 处为零")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_wgan_div.png", dpi=150)
print("图已保存：fig_05_10_wgan_div.png")
