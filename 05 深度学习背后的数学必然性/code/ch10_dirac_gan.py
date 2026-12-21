# -*- coding: utf-8 -*-
"""
Dirac GAN：GAN 动力学阶段的极简模型
两维真样本 0、假样本 θ、线性判别器 D(x)=φ·x。
数值积分各变体的耦合梯度场，检验均衡点处线性化的特征值，
并用权重滑动平均(EMA)把振荡轨迹投影到它的振荡中心。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.RandomState(42)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rhs_vanilla(s):
    th, ph = s[:2], s[2:]
    sig = sigmoid(th @ ph)
    return np.concatenate([(1.0 - sig) * ph, -sig * th])


def rhs_wgan(s):
    th, ph = s[:2], s[2:]
    n = np.linalg.norm(ph)
    return np.concatenate([ph / n, -th / n + (th @ ph) * ph / n ** 3])


def rhs_wgangp(s, lam, c):
    th, ph = s[:2], s[2:]
    n = np.linalg.norm(ph)
    radial = 1.0 if c == 0.0 else (1.0 - c / n)
    return np.concatenate([ph, -th - 2.0 * lam * radial * ph])


def rhs_ganqp(s, lam):
    th, ph = s[:2], s[2:]
    return np.concatenate([ph, -th - (th @ ph) * th / (lam * np.linalg.norm(th))])


def rhs_ganqp_l2(s, lam, mu):
    th, ph = s[:2], s[2:]
    return np.concatenate([ph, -th - (th @ ph) * th / (lam * np.linalg.norm(th)) - mu * ph])


def rk4(f, s0, dt, T):
    n = int(round(T / dt))
    traj = np.empty((n + 1, 4))
    traj[0] = s0
    s = s0.copy()
    for i in range(n):
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        traj[i + 1] = s
    return traj


# ---------------- 均衡点线性化：解析雅可比 ----------------
def eig_vanilla():
    return np.linalg.eigvals(np.array([[0.0, -0.5], [0.5, 0.0]]))


def eig_wgangp(lam):
    return np.linalg.eigvals(np.array([[-2.0 * lam, -1.0], [1.0, 0.0]]))


def eig_ganqp_l2(lam, mu):
    # 在 θ=0 附近 (θ·φ)θ/(λ||θ||) 的一阶项与方向有关，量级为 O(||θ||)
    return np.linalg.eigvals(np.array([[-mu, -1.0], [1.0, 0.0]]))


s0 = np.array([0.8, 0.2, 0.3, -0.4])
dt, T = 0.05, 300.0

traj = {
    "vanilla": rk4(rhs_vanilla, s0, dt, T),
    "wgan": rk4(rhs_wgan, s0, dt, T),
    "gp0": rk4(lambda s: rhs_wgangp(s, 1.0, 0.0), s0, dt, T),
    "gp1": rk4(lambda s: rhs_wgangp(s, 1.0, 1.0), s0, dt, T),
    "qp": rk4(lambda s: rhs_ganqp(s, 0.5), s0, dt, T),
    "qp_l2": rk4(lambda s: rhs_ganqp_l2(s, 0.5, 0.1), s0, dt, T),
    "vanilla_l2": rk4(lambda s: rhs_vanilla(s) - np.concatenate([np.zeros(2), 0.1 * s[2:]]), s0, dt, T),
}

stats = {}
for k, v in traj.items():
    r = np.linalg.norm(v[:, :2], axis=1)
    tail = r[-400:]
    # 尾部绕原点的累计转角，用来区分"停在原点"与"绕圈"
    ang = np.unwrap(np.arctan2(v[-400:, 1], v[-400:, 0]))
    stats[k] = dict(final=r[-1], mean=tail.mean(), rmin=tail.min(), rmax=tail.max(),
                    sweep=abs(ang[-1] - ang[0]))

# EMA：Θ_{n+1}=αΘ_n+(1-α)θ_{n+1}
def ema(x, alpha):
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * out[i - 1] + (1 - alpha) * x[i]
    return out


# vanilla 的极限轨道是半径 R、角频率 0.5 的圆；用解析轨道检验 EMA 的稳态增益
Rorb = stats["vanilla"]["final"]
n_orb = np.arange(20000)
orbit = Rorb * np.stack([np.cos(0.5 * dt * n_orb), np.sin(0.5 * dt * n_orb)], axis=1)
ems = {}
for alpha in (0.9, 0.99, 0.999):
    e = ema(orbit, alpha)[-5000:]
    ems[alpha] = dict(dist=np.linalg.norm(e, axis=1).mean(),
                      amp=np.linalg.norm(e - e.mean(0), axis=1).mean())

# 线性化守恒量 θ²+φ² 的相对漂移：只积分线性化场
def rhs_linear(s):
    th, ph = s[:2], s[2:]
    return np.concatenate([0.5 * ph, -0.5 * th])


lin = rk4(rhs_linear, np.array([0.72, 0.18, 0.27, -0.36]), dt, T)
energy = np.sum(lin ** 2, axis=1)
energy_drift = (energy[-1] - energy[0]) / energy[0]
# 非线性轨迹的半径：尾部 min/max 说明是否收缩
r = np.linalg.norm(traj["vanilla"][:, :2], axis=1)
q = len(r) // 4
min_early, min_late = r[:q].min(), r[-q:].min()

# WGAN-GP(c=1) 的极限环半径与振荡幅度
p1 = traj["gp1"]
th_r = np.linalg.norm(p1[-500:, :2], axis=1)
ph_n = np.linalg.norm(p1[-500:, 2:], axis=1)

print("=== 均衡点线性化特征值 ===")
print("vanilla           :", np.round(eig_vanilla(), 6))
print("WGAN-GP c=0 lam=1 :", np.round(eig_wgangp(1.0), 6))
print("GAN-QP  +L2 mu=.1 :", np.round(eig_ganqp_l2(0.5, 0.1), 6))
print()
print("=== 轨迹统计 (T=%.0f, 末段 400 步) ===" % T)
for k in traj:
    st = stats[k]
    print("%-10s final=%.6f mean=%.6f min=%.6g max=%.6g sweep=%.3f" %
          (k, st["final"], st["mean"], st["rmin"], st["rmax"], st["sweep"]))
print()
print("=== 线性化守恒量 ===")
print("theta^2+phi^2 relative drift:", "%.3e" % energy_drift)
print("vanilla min radius early/late: %.6f / %.6f" % (min_early, min_late))
print()
print("=== 角动量 L=theta x phi ===")
for k in ("vanilla", "qp", "wgan"):
    v = traj[k]
    L = v[:, 0] * v[:, 3] - v[:, 1] * v[:, 2]
    print("%-8s L0=%.6f Lfinal=%.6f relative drift=%.3e" %
          (k, L[0], L[-1], abs(L[-1] - L[0]) / abs(L[0])))
print()
print("=== WGAN-GP c=1 极限环 ===")
print("||theta|| tail mean=%.6f amp=%.6f" % (th_r.mean(), np.abs(th_r - th_r.mean()).mean()))
print("||phi||-1 max=%.3e" % np.max(np.abs(ph_n - 1.0)))
print()
print("=== EMA 投射到振荡中心 (vanilla) ===")
for a in ems:
    print("alpha=%.3f  ||EMA||=%.6f  residual amp=%.6f  gain=%.6f" %
          (a, ems[a]["dist"], ems[a]["amp"], ems[a]["amp"] / stats["vanilla"]["mean"]))
# 理论增益 |H(w)|=(1-a)/sqrt(1-2a cos(w dt)+a^2)
for a in ems:
    w = 0.5 * dt
    H = (1 - a) / np.sqrt(1 - 2 * a * np.cos(w) + a ** 2)
    print("alpha=%.3f theory gain=%.6f" % (a, H))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
ax = axes[0]
for k, c in [("vanilla", "C0"), ("wgan", "C1"), ("gp0", "C2"), ("gp1", "C3"),
             ("qp", "C4"), ("qp_l2", "C5"), ("vanilla_l2", "C6")]:
    ax.plot(traj[k][:, 0], traj[k][:, 1], lw=1.0, label=k, color=c)
ax.scatter([0], [0], marker="*", s=180, color="red", zorder=5)
ax.set_xlabel(r"$\theta_1$"); ax.set_ylabel(r"$\theta_2$")
ax.set_title("Dirac GAN 的优化轨迹"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

ax = axes[1]
names = list(traj.keys())
ax.bar(range(len(names)), [stats[k]["final"] for k in names], color="C0", alpha=0.75)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, fontsize=8)
ax.set_ylabel(r"终点 $\|\theta\|$"); ax.set_title("终点是否落在均衡点")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
t = n_orb * dt
ax.plot(t, np.linalg.norm(orbit, axis=1), lw=0.8, label=r"$\|\theta_t\|$ (周期轨道)")
for a in ems:
    e = ema(orbit, a)
    ax.plot(t, np.linalg.norm(e, axis=1), lw=1.2, label="EMA alpha=%.3f" % a)
ax.set_xlabel("time"); ax.set_ylabel(r"到均衡点的距离")
ax.set_title("EMA 把振荡轨迹压向中心"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_dirac_gan.png", dpi=150)
print("saved fig_05_10_dirac_gan.png")
