"""
Batch Size 增大时学习率如何变化：单调饱和与 Surge 现象
参考：苏剑林《当Batch Size增大时，学习率该如何随之变化？》
      https://spaces.ac.cn/archives/10542

二阶展开 + 最优学习率 eta* = argmin E[L(w - eta*phi_B)] 给出
   SGD :  eta* = eta_max / (1 + B_noise/B)
   Adam:  eta* = beta*(nu . g) / (tr H + beta^2 * sum_{i!=j} nu_i nu_j H_ij)
          ~ eta_max * 2 / (beta_noise/beta + beta/beta_noise),  beta = (1+pi*kappa^2/(2B))^{-1/2}
beta_noise < 1 时 eta*(B) 在 B_noise = pi*kappa^2*beta_n^2/(2(1-beta_n^2)) 处取到峰值 (=eta_max)。
数据效率 (S/S_min - 1)(E/E_min - 1) = 1。

运行：python ch06_batchsize_lr_scaling.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import erf, exp, sqrt, pi

Phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0))))
erfv = np.vectorize(erf)

rng = np.random.default_rng(1054)

# ---------------- 1) E[sign(g + sigma z/sqrt(B))] = erf(g sqrt(B)/(sigma sqrt 2)) ----------------
def mc_sign(g, sig, B, n=800000):
    z = rng.standard_normal(n)
    return float(np.mean(np.sign(g + sig * z / sqrt(B))))


g1, sig1 = 0.8, 1.1
errs = []
for B in [1.0, 4.0, 16.0, 64.0]:
    th = erf(g1 * sqrt(B) / (sig1 * sqrt(2.0)))
    mc = mc_sign(g1, sig1, B)
    errs.append(abs(mc - th) / abs(th))
    print("[1] B=%4.0f: erf 理论 %.4f, 蒙特卡洛 %.4f" % (B, th, mc))
print("[1] E[sign] 的 erf 闭式解 vs 蒙特卡洛：最大相对误差 %.2f%%" % (100 * max(errs)))

# erf(x) ~ x/sqrt(x^2 + pi/4) 的精度
xs = np.linspace(-4, 4, 40001)
apx = xs / np.sqrt(xs * xs + pi / 4.0)
print("[1] erf 的初等近似最大绝对误差 %.4f（仅保留形状，不影响渐近阶）"
      % float(np.max(np.abs(erfv(xs) - apx))))

# ---------------- 2) SGD 的 eta*：扫描最优学习率 vs 闭式解 ----------------
n = 5
Hm = np.diag(np.linspace(1.0, 3.0, n))
wstar = rng.standard_normal(n)
w = wstar + 0.4 * rng.standard_normal(n)
g = Hm @ (w - wstar)
Sig = np.diag(np.linspace(0.5, 1.5, n))
trSH = float(np.trace(Sig @ Hm))
eta_max = float(g @ g) / float(g @ Hm @ g)
B_noise = trSH / float(g @ Hm @ g)


def L(x):
    d = x - wstar
    return 0.5 * float(d @ Hm @ d)


err_sgd = []
for B in [1.0, 8.0, 64.0]:
    eta_th = eta_max / (1.0 + B_noise / B)
    z = rng.standard_normal((20000, n))
    gt = g + z @ np.sqrt(Sig / B).T          # g + N(0, Sigma/B) 的样本
    etas = np.linspace(0.0, 3.0 * eta_th, 600)
    vals = [np.mean([L(w - e * gt_i) for gt_i in gt[::20]]) for e in etas]
    eta_emp = etas[int(np.argmin(vals))]
    err_sgd.append(abs(eta_emp - eta_th) / eta_th)
    print("[2] B=%4.0f: eta* 理论 %.4f, 蒙特卡洛扫描 %.4f, 相对误差 %.2f%%"
          % (B, eta_th, eta_emp, 100 * abs(eta_emp - eta_th) / eta_th))
print("[2] SGD eta*(B)=eta_max/(1+B_noise/B) 的核验：最大相对误差 %.2f%%" % (100 * max(err_sgd)))

# ---------------- 3) Adam：Surge 峰位与峰高 ----------------
gv = np.array([1.0, 0.8, 0.6, 0.5])
sv = np.array([1.0, 1.2, 0.9, 1.1])
Ha = np.full((4, 4), 0.6)
np.fill_diagonal(Ha, 1.0)
D = float(np.trace(Ha))
O = float(Ha.sum()) - D
kap2 = float(np.mean((sv / gv) ** 2))
beta_n = sqrt(D / O)
B_noise_adam = pi * kap2 * beta_n ** 2 / (2.0 * (1.0 - beta_n ** 2))
B_n2 = pi * kap2 * beta_n ** 2 / (2.0 * (1.0 + beta_n ** 2))
eta_max_adam = float(np.abs(gv).sum()) / (2.0 * sqrt(D * O))


def eta_adam(B):
    beta = 1.0 / sqrt(1.0 + pi * kap2 / (2.0 * B))
    num = beta * float(np.abs(gv).sum())
    den = D + beta ** 2 * O
    return num / den


gridB = np.logspace(-4, 4, 4000)
ys = np.array([eta_adam(B) for B in gridB])
imax = int(np.argmax(ys))
print("[3] beta_noise=sqrt(D/O)=%.4f (<1 才有 Surge)，B_noise(理论)=%.4f" % (beta_n, B_noise_adam))
print("[3] 数值峰位 B=%.4f，相对误差 %.2e；峰值 %.4f vs eta_max %.4f，相对误差 %.2e"
      % (gridB[imax], abs(gridB[imax] - B_noise_adam) / B_noise_adam,
         ys[imax], eta_max_adam, abs(ys[imax] - eta_max_adam) / eta_max_adam))

# 与 eta_max*2/(beta_n/beta+beta/beta_n) 逐点比较
tol = 0.0
for B in [0.5, 1.0, 5.0, 20.0, 200.0]:
    beta = 1.0 / sqrt(1.0 + pi * kap2 / (2.0 * B))
    appr = eta_max_adam * 2.0 / (beta_n / beta + beta / beta_n)
    tol = max(tol, abs(appr - eta_adam(B)) / eta_adam(B))
print("[3] eta_max*2/(beta_n/beta+beta/beta_n) 与 eta*(B) 的最大相对偏差 %.2e" % tol)

# 小 B 的 sqrt(B) 标度
mask = gridB < B_noise_adam / 1000.0
slope = np.polyfit(np.log(gridB[mask]), np.log(ys[mask]), 1)[0]
print("[3] B << B_noise 时 log-log 拟合斜率 %.4f（理论 0.5000）" % slope)

# ---------------- 4) 数据效率关系 ----------------
print("[4] 1/B_noise-2 - 1/B_noise = %.6f, 4/(pi*kappa^2) = %.6f"
      % (1.0 / B_n2 - 1.0 / B_noise_adam, 4.0 / (pi * kap2)))
mx = 0.0
for B in [0.1, 1.0, 10.0, 1000.0]:
    S = 1.0 + B_n2 / B
    E = 1.0 + B / B_n2
    mx = max(mx, abs((S - 1.0) * (E - 1.0) - 1.0))
print("[4] (S/S_min-1)(E/E_min-1)-1 的最大偏差 %.2e" % mx)
print("[4] B_noise-2 = %.4f, B_noise = %.4f, kappa^2 = %.4f" % (B_n2, B_noise_adam, kap2))

# ---------------- 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.loglog(gridB, ys, "k-", lw=1.6, label=r"$\eta^*(B)$ (Adam)")
ax.loglog(gridB, eta_max_adam / (1.0 + B_noise_adam / gridB), "--", lw=1.0,
          label=r"$\eta_{max}/(1+B_{noise}/B)$ (SGD)")
ax.axvline(B_noise_adam, color="r", ls=":", lw=1.0, label=r"$B_{noise}$")
ax.axhline(eta_max_adam, color="gray", ls=":", lw=1.0)
ax.set_xlabel("batch size B")
ax.set_ylabel(r"$\eta^*$")
ax.set_title("Adam: an interior peak (Surge)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
Bs = np.logspace(-2, 3, 300)
ax.loglog(Bs / B_n2, 1.0 + B_n2 / Bs, "C0-", label=r"$S/S_{min}$")
ax.loglog(Bs / B_n2, 1.0 + Bs / B_n2, "C1-", label=r"$E/E_{min}$")
ax.set_xlabel(r"$B/B_{noise\text{-}2}$")
ax.set_ylabel("ratio")
ax.set_title(r"Data efficiency: $(S/S_{min}-1)(E/E_{min}-1)=1$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("fig_05_06_batchsize_lr_scaling.png", dpi=150)
print("图已保存：fig_05_06_batchsize_lr_scaling.png")
