# -*- coding: utf-8 -*-
"""信息瓶颈 = 率失真 + 高斯通道：遗忘为什么把后验压成正态。

对应小节：10.71 前沿进展：信息瓶颈是率失真——遗忘为什么把后验压成高斯通道

IB 的目标是 min I(X;Z) - beta I(Z;Y)。在变分形式下
    I(X;Z) <= E_x KL(p(z|x) || q(z)),
把 q(z) 取成 N(0,I) 就得到 VIB 的 KL 正则项。本脚本核验三件事：
1) 高斯信源的率失真函数 R(D)=1/2 log(sigma^2/D)，且达到它的最优测试
   通道 Z=aX+bN 恰是高斯通道（后验也是高斯）；
2) 给定方差，高斯分布的微分熵最大，所以"把后验压成高斯"是最不浪费
   容量的遗忘方式；
3) 高斯对线性插值封闭（卷积），而非高斯先验不封闭。

运行：python ch10_info_bottleneck.py
"""
import numpy as np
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

rng = np.random.default_rng(20181127)
M = 400000

# ---------------- 1. 高斯率失真与最优测试通道 ----------------
Ds = np.array([0.5, 0.25, 0.1, 0.05, 0.02])
X = rng.normal(size=M)
Nn = rng.normal(size=M)
rows = []
for D in Ds:
    a = np.sqrt(1.0 - D)
    b = np.sqrt(D)
    Z = a * X + b * Nn
    Xhat = a * Z                       # 高斯后验的 MMSE 估计
    mse = float(np.mean((X - Xhat) ** 2))
    varZ = float(np.var(Z))
    I = 0.5 * np.log(varZ / b ** 2)
    R = 0.5 * np.log(1.0 / D)
    rows.append((D, mse, I, R, varZ))
rows = np.array(rows)

# ---------------- 2. 给定方差，高斯熵最大 ----------------
h_gauss = 0.5 * np.log(2 * np.pi * np.e)
h_unif = np.log(2 * np.sqrt(3.0))                 # 方差 1 的均匀分布
b_lap = 1.0 / np.sqrt(2.0)
h_lap = 1.0 + np.log(2 * b_lap)                   # 方差 1 的 Laplace
s_log = np.sqrt(3.0) / np.pi
h_log = 2.0 + np.log(s_log)                       # 方差 1 的 logistic

# ---------------- 3. VIB 的 KL 项：解析式与蒙特卡洛 ----------------
mus = np.array([0.0, 1.0, 2.0])
sigs = np.array([1.0, 0.5, 0.2])
kl_rows = []
for mu, sig in zip(mus, sigs):
    kl_ana = 0.5 * (mu ** 2 + sig ** 2 - 1.0 - np.log(sig ** 2))
    zs = mu + sig * rng.normal(size=M)
    logp = -0.5 * np.log(2 * np.pi * sig ** 2) - 0.5 * (zs - mu) ** 2 / sig ** 2
    logq = -0.5 * np.log(2 * np.pi) - 0.5 * zs ** 2
    kl_mc = float(np.mean(logp - logq))
    kl_rows.append((mu, sig, kl_ana, kl_mc, abs(kl_ana - kl_mc)))
kl_rows = np.array(kl_rows)

# ---------------- 4. 变分上界的精确恒等式（离散情形） ----------------
px = np.array([0.5, 0.3, 0.2])
enc = np.array([[0.7, 0.2, 0.1, 0.0],
                [0.1, 0.5, 0.3, 0.1],
                [0.0, 0.2, 0.4, 0.4]])
qz = np.array([0.4, 0.3, 0.2, 0.1])
pz = px @ enc
I_xz = 0.0
E_kl_q = 0.0
for x in range(3):
    for z in range(4):
        if enc[x, z] <= 0:
            continue
        I_xz += px[x] * enc[x, z] * np.log(enc[x, z] / pz[z])
        E_kl_q += px[x] * enc[x, z] * np.log(enc[x, z] / qz[z])
kl_pz_q = np.sum(pz * np.log(pz / qz))
gap = E_kl_q - I_xz

# ---------------- 5. 高斯对线性插值封闭 ----------------
d = 8
z1 = rng.normal(size=(M, d))
z2 = rng.normal(size=(M, d))
alpha = 0.6
beta = np.sqrt(1 - alpha ** 2)
z = alpha * z1 + beta * z2
cov = np.cov(z.T)
cov_err = np.linalg.norm(cov - np.eye(d)) / np.linalg.norm(np.eye(d))

u1 = rng.uniform(-1, 1, size=M)
u2 = rng.uniform(-1, 1, size=M)
tri = (u1 + u2) / np.sqrt(2.0)
tri_var = float(np.var(tri))
tri_kurt = float(np.mean((tri - tri.mean()) ** 4) / tri_var ** 2 - 3.0)

print("=== 高斯率失真 ===")
for D, mse, I, R, varZ in rows:
    print("D=%.2f：实测 MSE=%.6f，I=%.6f nat，R(D)=%.6f，Var(Z)=%.6f" % (D, mse, I, R, varZ))
print("=== 给定方差的最大熵 ===")
print("高斯 %.6f，logistic %.6f，Laplace %.6f，均匀 %.6f" % (h_gauss, h_log, h_lap, h_unif))
print("=== VIB 的 KL 项 ===")
for mu, sig, ka, km, err in kl_rows:
    print("mu=%.1f sigma=%.1f：解析 %.6f，蒙特卡洛 %.6f，差 %.2e" % (mu, sig, ka, km, err))
print("=== 变分上界的恒等式 ===")
print("I(X;Z)=%.6f，E_x KL(p(z|x)||q(z))=%.6f，KL(p(z)||q(z))=%.6f"
      % (I_xz, E_kl_q, kl_pz_q))
print("E_x KL - I(X;Z) = %.6f（应等于 KL(p(z)||q(z))，误差 %.2e）"
      % (gap, abs(gap - kl_pz_q)))
print("=== 高斯插值 ===")
print("alpha=%.1f：协方差与 (alpha^2+beta^2)I 的相对误差 %.3e" % (alpha, cov_err))
print("均匀插值：方差 %.6f，超额峰度 %.4f（正态为 0）" % (tri_var, tri_kurt))

# ---------------- 6. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.plot(rows[:, 0], rows[:, 3], "o-", label="$R(D)=\\frac{1}{2}\\log(1/D)$")
ax.plot(rows[:, 0], rows[:, 1], "s--", label="实测 MSE")
ax.set_xlabel("目标失真 $D$")
ax.set_ylabel("速率（nat）/ 失真")
ax.set_title("高斯信源：率失真曲线与测试通道")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
names = ["高斯", "logistic", "Laplace", "均匀"]
vals = [h_gauss, h_log, h_lap, h_unif]
bars = ax.bar(names, vals, color=["#4c72b0", "#55a868", "#dd8452", "#c44e52"])
ax.axhline(h_gauss, ls=":", color="gray")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.3f" % v, ha="center", fontsize=8)
ax.set_ylabel("微分熵（nat）")
ax.set_title("方差同为 1：高斯的熵最大")
ax.grid(alpha=0.3)

ax = axes[2]
ax.hist(tri, bins=80, density=True, alpha=0.6, label="均匀插值")
xs = np.linspace(-2, 2, 400)
ax.plot(xs, np.exp(-0.5 * xs ** 2) / np.sqrt(2 * np.pi), lw=1.8, label="标准正态")
ax.set_xlabel("取值")
ax.set_ylabel("密度")
ax.set_title("均匀分布对插值不封闭")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_info_bottleneck.png", dpi=150)
print("图已保存：fig_05_10_info_bottleneck.png")
