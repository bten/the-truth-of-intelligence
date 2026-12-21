# -*- coding: utf-8 -*-
"""从动力学角度看优化算法（三）：损失变化率给出的方向判据与 Polyak 步长。

对应小节：6.80 前沿进展：为什么是梯度下降——损失变化率给出的方向判据

核心恒等式
    dL/dt = <grad L, theta_dot>
固定 ||theta_dot||，右端在 theta_dot ∝ -grad L 时取最小；更一般地，只要
内积为负，L 就单调下降。取 L1 方向 theta_dot = -sign(g) 得 dL/dt = -||g||_1；
取 Polyak 方向 theta_dot = -L g / ||g||^2 得 dL/dt = -L，即 L(t) = e^{-t}。

运行：python ch06_ode_direction.py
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

rng = np.random.default_rng(20190108)


def f(x):
    return x * (x - 1) * (x - 3) ** 2 + 1.6227


def g(x):
    return 4 * x ** 3 - 21 * x ** 2 + 30 * x - 9


# ---------------- 1. 方向判据：内积为负即可下降 ----------------
x0 = np.array([1.0, 1.0])
H2 = np.diag([2.0, 6.0])           # L(x) = x1^2 + 3 x2^2
grad = H2 @ x0
phi = rng.uniform(0, 2 * np.pi, 20000)
u = np.stack([np.cos(phi), np.sin(phi)], axis=1)
inner = u @ grad
h = 1e-6
dec = np.array([0.5 * (x0 + h * ui) @ H2 @ (x0 + h * ui)
                - 0.5 * x0 @ H2 @ x0 for ui in u])
keep = np.abs(inner) > 1e-3 * np.linalg.norm(grad)
agree = np.mean((inner[keep] < 0) == (dec[keep] < 0))
frac_desc = np.mean(inner < 0)

# ---------------- 2. dL/dt = <g, theta_dot> 的数值核验 ----------------
def rk4(rhs, y0, h, n):
    ys = np.empty(n + 1)
    ys[0] = y0
    y = y0
    for k in range(n):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * h * k1)
        k3 = rhs(y + 0.5 * h * k2)
        k4 = rhs(y + h * k3)
        y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        ys[k + 1] = y
    return ys


traj = rk4(lambda x: -g(x), 0.8, 1e-4, 20000)
sel = np.abs(g(traj[:-1])) > 1.0
fd = np.diff(f(traj)) / 1e-4
ref = -g(traj[:-1]) ** 2
identity_err = np.max(np.abs(fd[sel] - ref[sel])) / np.max(np.abs(ref[sel]))

# L1 方向：在远离驻点的若干点上做单步有限差分
probe = np.array([-0.5, 0.2, 0.8, 1.5, 2.2, 3.6, 4.5])
eps = 1e-4
l1_fd = np.array([(f(x - eps * np.sign(g(x))) - f(x)) / eps for x in probe])
l1_ref = -np.abs(g(probe))
l1_err = np.max(np.abs(l1_fd - l1_ref)) / np.max(np.abs(l1_ref))

# ---------------- 3. Polyak 步长：dL/dt = -L ----------------
a = 2.0
xs = rk4(lambda x: -(0.5 * a * x * x) * (a * x) / (a * x) ** 2, 1.0, 1e-3, 5000)
ts = np.arange(len(xs)) * 1e-3
Ls = 0.5 * a * xs ** 2
rel_polyak = abs(Ls[-1] - np.exp(-ts[-1])) / np.exp(-ts[-1])
slope = np.polyfit(ts[500:], np.log(Ls[500:]), 1)[0]

# ---------------- 4. 截断 Polyak 逃离局部极小 ----------------
def clipped_polyak(x0, hstep, nstep, M=1000.0):
    xs = [x0]
    for _ in range(nstep):
        x = xs[-1]
        gp = g(x)
        delta = -np.sign(gp) * min(abs(gp) / gp ** 2, M) * f(x)
        xs.append(x + delta * hstep)
    return np.array(xs)


x_poly = clipped_polyak(4.0, 1e-3, 20000)
t_poly = np.arange(len(x_poly)) * 1e-3
x_poly_big = clipped_polyak(4.0, 1e-2, 2500)
x_poly_small = clipped_polyak(4.0, 1e-4, 60000)

x_gd = [4.0]
for _ in range(20000):
    x_gd.append(x_gd[-1] - 0.002 * g(x_gd[-1]))
x_gd = np.array(x_gd)
t_gd = np.arange(len(x_gd)) * 0.002

x_sign = [4.0]
for _ in range(4000):
    x_sign.append(x_sign[-1] - 0.002 * np.sign(g(x_sign[-1])))
x_sign = np.array(x_sign)
t_sign = np.arange(len(x_sign)) * 0.002

# 全局极小点（数值求根 g(x)=0 中唯一使 f=0 的那个）
roots = np.roots([4, -21, 30, -9])
roots = np.real(roots[np.abs(np.imag(roots)) < 1e-8])
x_global = float(roots[np.argmin([f(r) for r in roots])])

def first_hit(xs, ts, target, tol=0.05):
    idx = np.where(np.abs(xs - target) < tol)[0]
    return float(ts[idx[0]]) if len(idx) else float("nan")

# ---------------- 5. 符号流的有限时间到达 ----------------
eta = 0.1
y = 1.0
steps = 0
while abs(y) > 1e-12 and steps < 1000:
    y = y - eta * np.sign(2.0 * y)
    steps += 1

print("=== 方向判据（二维，20000 个随机方向）===")
print("内积为负的方向占比 %.6f" % frac_desc)
print("内积符号与有限差分符号一致率 %.6f（剔除 |cos|<1e-3 后 %d 个）"
      % (agree, int(keep.sum())))
print("=== 变化率恒等式 ===")
print("梯度流相对误差 %.3e（|g|>1 的 %d 个点）" % (identity_err, int(sel.sum())))
print("L1 方向最大相对误差 %.3e" % l1_err)
print("=== Polyak 步长 ===")
print("L(t) 与 e^{-t} 在 t=5 的相对误差 %.3e" % rel_polyak)
print("log L 的拟合斜率 %.6f" % slope)
print("=== 逃逸实验（四元函数，x0=4）===")
print("全局极小点 x*=%.6f，f(x*)=%.6f" % (x_global, f(x_global)))
print("梯度下降终点 %.6f" % x_gd[-1])
print("符号流终点 %.6f，末段抖动幅度 %.6f"
      % (x_sign[-1], x_sign[-100:].max() - x_sign[-100:].min()))
print("截断 Polyak 终点 %.6f" % x_poly[-1])
print("首次进入 |x-x*|<0.05 的时刻：GD %.3f，符号流 %.3f，Polyak %.3f"
      % (first_hit(x_gd, t_gd, x_global),
         first_hit(x_sign, t_sign, x_global),
         first_hit(x_poly, t_poly, x_global)))
print("步长敏感性：h=1e-4 终点 %.6f，h=1e-2 终点 %.6f（|x|max=%.3f）"
      % (x_poly_small[-1], x_poly_big[-1], np.max(np.abs(x_poly_big))))
print("=== 符号流的有限时间到达（二次函数）===")
print("x0=1, eta=0.1：%d 步后 |x|=%.3e" % (steps, abs(y)))

# ---------------- 6. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.plot(t_poly, x_poly, lw=1.5, label="截断 Polyak")
ax.plot(t_gd[::20], x_gd[::20], lw=1.2, label="梯度下降")
ax.plot(t_sign, x_sign, lw=1.0, alpha=0.8, label="符号流")
ax.axhline(x_global, ls=":", color="gray", lw=0.9)
ax.text(0.15, x_global + 0.1, "$x^*=%.3f$" % x_global, fontsize=8)
ax.set_xlim(0, 10)
ax.set_ylim(-0.2, 4.3)
ax.set_xlabel("$t$")
ax.set_ylabel("$\\theta(t)$")
ax.set_title("同一初值，不同方向的轨迹")
ax.legend(fontsize=8)

ax = axes[1]
ax.semilogy(ts, Ls / Ls[0], lw=1.5, label="Polyak 实测")
ax.semilogy(ts, np.exp(-ts), "k--", lw=1.0, label="$e^{-t}$")
gd_quad = (1 - 0.001 * a) ** np.arange(5001)
ax.semilogy(ts, gd_quad, lw=1.0, label="梯度下降 $\\eta=10^{-3}$")
ax.set_xlabel("$t$")
ax.set_ylabel("$L(t)/L(0)$")
ax.set_title("Polyak 步长把损失变成严格的指数衰减")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ang = np.linspace(0, np.pi, 400)
ax.plot(ang * 180 / np.pi, np.cos(ang), "k-", lw=1.2,
        label="$\\cos\\angle(\\dot\\theta,-\\nabla L)$")
ax.axhline(0, color="gray", lw=0.8)
ax.axvline(90, color="gray", ls=":", lw=0.8)
ax.scatter(np.degrees(np.arccos(np.clip(-inner[keep] / np.linalg.norm(grad), -1, 1)))[::40],
           (dec[keep] / h / np.linalg.norm(grad))[::40], s=8, alpha=0.5,
           label="有限差分实测")
ax.set_xlabel("更新方向与 $-\\nabla L$ 的夹角（度）")
ax.set_ylabel("$\\dot L/\\|\\nabla L\\|$")
ax.set_title("内积判据：90 度是下降与上升的分界")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_06_ode_direction.png", dpi=150)
print("图已保存：fig_05_06_ode_direction.png")
