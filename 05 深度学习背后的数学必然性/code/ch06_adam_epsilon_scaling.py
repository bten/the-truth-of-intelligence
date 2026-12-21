"""
Adam 的 epsilon 如何影响学习率-Batch Size 的 Scaling Law
参考：苏剑林《Adam的epsilon如何影响学习率的Scaling Law？》
      https://spaces.ac.cn/archives/10563

Adam 的 sign(x) 换成 softsign(x, eps) = x / sqrt(x^2 + eps^2)，用 clip 近似求期望，
得到 E[phi] ~ beta * softsign(g, eps)，beta = (1 + pi*kappa^2/(2B))^{-1/2}，于是

    eta*(B) = beta * (nu . g) / ( beta^2 * nu^T H nu + (1 - beta^2) * tr H ),  nu_i = softsign(g_i, eps)

Surge（学习率先增后减）的峰位由 beta 的极值点 beta* = sqrt(tr H / (nu^T H nu - tr H)) 决定。
eps 增大时 nu_i 变小，峰消失，eps -> inf 时退化为 SGD 的公式。

运行：python ch06_adam_epsilon_scaling.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import erf, exp, sqrt, pi

Phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0))))
phi_pdf = np.vectorize(lambda z: exp(-0.5 * z * z) / sqrt(2.0 * pi))
erfv = np.vectorize(erf)

rng = np.random.default_rng(1056)


# ---------------- 1) erf 闭式解 = clip 的精确积分 ----------------
def exp_clip(mu, s):
    """E[clip(N(mu, s^2), -1, 1)] 的闭式解"""
    a, b = (-1.0 - mu) / s, (1.0 - mu) / s
    return (mu * (Phi(b) - Phi(a)) + s * (phi_pdf(a) - phi_pdf(b))
            + (1.0 - Phi(b)) - Phi(a))


def exp_softsign_erf(g, sig, B, eps):
    """原文用 erf 表达的 E[softsign(g + sig*z/sqrt(B), eps)]（clip 近似的解析积分）"""
    a = g * sqrt(B) / sig
    b = eps * sqrt(B) / sig
    e1, e2 = erfv((a + b) / sqrt(2.0)), erfv((a - b) / sqrt(2.0))
    return (0.5 * (e1 + e2) + a / (2.0 * b) * (e1 - e2)
            + (np.exp(-0.5 * (a + b) ** 2) - np.exp(-0.5 * (a - b) ** 2))
            / (b * sqrt(2.0 * pi)))


g1, sig1, B1, eps1 = 0.7, 1.3, 8.0, 0.4
e_erf = exp_softsign_erf(g1, sig1, B1, eps1)
e_clip = exp_clip(g1 / eps1, sig1 / (eps1 * sqrt(B1)))
print("[1] erf 闭式解 vs clip 精确积分：%.12f, %.12f, 相对误差 %.2e"
      % (e_erf, e_clip, abs(e_erf - e_clip) / abs(e_clip)))

# ---------------- 2) beta 近似 vs 蒙特卡洛 ----------------
def mc_mean(g, sig, B, eps, n=400000):
    z = rng.standard_normal(n)
    x = g + sig * z / sqrt(B)
    return float(np.mean(x / np.sqrt(x * x + eps * eps)))


def approx_mean(g, sig, B, eps):
    """g/sig / sqrt((g^2+eps^2)/sig^2 + pi/(2B))"""
    return (g / sig) / sqrt((g * g + eps * eps) / (sig * sig) + pi / (2.0 * B))


Bs = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
errs2 = []
for B in Bs:
    e_mc = mc_mean(g1, sig1, B, eps1)
    e_th = approx_mean(g1, sig1, B, eps1)
    errs2.append(abs(e_mc - e_th) / abs(e_mc))
print("[2] beta 近似 vs 蒙特卡洛（eps=%.2f, B=1..64）最大相对误差 %.2f%%" % (eps1, 100 * max(errs2)))
print("    B=%.0f: 理论 %.4f, 蒙特卡洛 %.4f" % (Bs[0], approx_mean(g1, sig1, Bs[0], eps1),
                                                mc_mean(g1, sig1, Bs[0], eps1, 800000)))

# ---------------- 3) eta*(B) 与 Surge ----------------
n = 4
gv = np.array([1.0, 0.8, 0.6, 0.5])
sv = np.array([1.0, 1.2, 0.9, 1.1])
H = np.full((n, n), 0.6)
np.fill_diagonal(H, 1.0)
trH = float(np.trace(H))
gHg_sgd = float(gv @ H @ gv)
sig2 = float(np.mean(sv ** 2))


def eta_star(B, eps):
    nu = gv / np.sqrt(gv * gv + eps * eps)
    kap2 = float(np.mean(sv * sv / (gv * gv + eps * eps)))
    beta = 1.0 / sqrt(1.0 + pi * kap2 / (2.0 * B))
    den = beta ** 2 * float(nu @ H @ nu) + (1.0 - beta ** 2) * trH
    return beta * float(nu @ gv) / den, beta, nu, kap2


gridB = np.logspace(-4, 4, 4000)
for eps in [0.01, 0.3, 1.0, 10.0]:
    ys = np.array([eta_star(B, eps)[0] for B in gridB])
    imax = int(np.argmax(ys))
    nu = eta_star(1.0, eps)[2]
    P = float(nu @ H @ nu)
    if P > trH:
        bstar = sqrt(trH / (P - trH))
        kap2 = eta_star(1.0, eps)[3]
        B_noise = pi * kap2 * bstar ** 2 / (2.0 * (1.0 - bstar ** 2))
        mono = ys[-1] > ys[0] and np.all(np.diff(ys) > -1e-12)
        print("[3] eps=%.2f: nu^T H nu=%.4f, tr H=%.1f, beta*=%.4f, "
              "B_noise(理论)=%.3f, 数值峰位 B=%.3f, 相对误差 %.2e, 单调=%s"
              % (eps, P, trH, bstar, B_noise, gridB[imax],
                 abs(gridB[imax] - B_noise) / B_noise, mono))
    else:
        print("[3] eps=%.2f: nu^T H nu=%.4f <= tr H=%.1f, 无峰值, 单调=%s"
              % (eps, P, trH, bool(np.all(np.diff(ys) > 0))))

# 峰值处 eta* = eta_max 的核验（eps=0.01）
eta_pk = float(np.max([eta_star(B, 0.01)[0] for B in gridB]))
nu0 = eta_star(1.0, 0.01)[2]
D, O = trH, float(nu0 @ H @ nu0) - trH
eta_max = float(nu0 @ gv) / (2.0 * sqrt(D * O))
print("[3] eps=0.01: 数值最大 eta*=%.4f, eta_max=%.4f, 相对误差 %.2e"
      % (eta_pk, eta_max, abs(eta_pk - eta_max) / eta_max))

# ---------------- 4) 小 B 的 sqrt(B) 标度 ----------------
mask = (gridB > 1e-4) & (gridB < 1e-2)
sB, sets = gridB[mask], np.array([eta_star(B, 0.01)[0] for B in gridB[mask]])
slope = np.polyfit(np.log(sB), np.log(sets), 1)[0]
print("[4] eps=0.01, 1e-4<B<1e-2 区间 log-log 拟合斜率 %.4f（理论 0.5000）" % slope)

# ---------------- 5) eps -> inf 时 eta*/eps 退化为 SGD ----------------
# softsign(g,eps) ~ g/eps，等价于把 SGD 的学习率缩小 eps 倍，故 eta* ~ eps * eta_SGD
for eps in [10.0, 100.0, 1000.0, 10000.0]:
    B = 16.0
    e_num = eta_star(B, eps)[0] / eps
    e_sgd = float(gv @ gv) / (gHg_sgd + pi * sig2 * trH / (2.0 * B))
    print("[5] eps=%.0f, B=16: eta*/eps=%.6e, SGD 极限 %.6e, 相对误差 %.2e"
          % (eps, e_num, e_sgd, abs(e_num - e_sgd) / e_sgd))

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
for eps, st in [(0.01, "o-"), (0.3, "s-"), (1.0, "^-"), (10.0, "d-")]:
    ys = np.array([eta_star(B, eps)[0] for B in gridB])
    ax.loglog(gridB, ys, st, ms=2.5, lw=1.2, label="eps=%.2f" % eps)
ax.set_xlabel("batch size B")
ax.set_ylabel(r"$\eta^*(B)$")
ax.set_title("Larger epsilon suppresses the Surge peak")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
eps_grid = np.logspace(-2, 4, 60)
rel = []
for eps in eps_grid:
    e_num = eta_star(16.0, eps)[0] / eps
    e_sgd = float(gv @ gv) / (gHg_sgd + pi * sig2 * trH / 32.0)
    rel.append(abs(e_num - e_sgd) / e_sgd)
ax.loglog(eps_grid, rel, "k-", lw=1.5, label=r"$|\eta^*/\epsilon-\eta_{SGD}|/\eta_{SGD}$")
ax.set_xlabel("epsilon")
ax.set_ylabel("relative error to SGD limit")
ax.set_title(r"$\epsilon\to\infty$: $\eta^*/\epsilon$ recovers SGD")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("fig_05_06_adam_epsilon_scaling.png", dpi=150)
print("图已保存：fig_05_06_adam_epsilon_scaling.png")
