# -*- coding: utf-8 -*-
"""从动力学角度看优化算法（二）：自适应学习率的连续极限。

对应小节：6.81 前沿进展：自适应学习率的连续极限——对角预条件与有限时间收敛

一维情形：欧拉格式的局部截断误差是 O(gamma^2)，而在 theta_dot = -L' 时
    theta(t+gamma) = theta(t) - gamma L' + O(gamma^2)，
所以 gamma |L'| 本身就是误差的度量。要求 gamma |L'| <= gamma_tilde 得
    gamma = gamma_tilde / |L'|，
梯度因此只剩符号信息，时间被逐点重标定。高维有两种推广：用总模长（标量学习率）
或用逐分量模长（对角学习率）。后者的连续极限是度量 diag(1/|g_i|) 下的梯度流，
在病态二次函数上使每个坐标以相同的时间常数到达极小点。

运行：python ch06_adaptive_lr_ode.py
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

# ---------------- 1. 局部截断误差：O(gamma^2)，尺度是 gamma|L'| ----------------
a = 2.0
x = 1.0
gammas = np.logspace(-4, -0.5, 40)
err_euler = np.abs(x * np.exp(-a * gammas) - x * (1 - a * gammas))
slope_err = np.polyfit(np.log(gammas), np.log(err_euler), 1)[0]
ratio = err_euler / (gammas * abs(a * x))

# ---------------- 2. 病态二次函数：三种时间重标定 ----------------
a_vec = np.array([100.0, 1.0, 0.01])
theta0 = np.ones(3)
tol = 0.05


def steps_to_tol(theta0, a_vec, update, max_iter=60000):
    th = theta0.copy()
    for k in range(1, max_iter + 1):
        th = update(th)
        if np.all(np.abs(th) < tol):
            return k
    return max_iter


def gd_update(th):
    eta = 1.0 / a_vec.max()
    return th - eta * a_vec * th


def scalar_adapt(th):
    g = a_vec * th
    gamma = 0.1 / (np.linalg.norm(g) + 1e-12)
    return th - gamma * g


def diag_adapt(th):
    g = a_vec * th
    gamma = 0.1 / (np.abs(g) + 1e-12)
    return th - gamma * g


steps_gd = steps_to_tol(theta0, a_vec, gd_update)
steps_scalar = steps_to_tol(theta0, a_vec, scalar_adapt)
steps_diag = steps_to_tol(theta0, a_vec, diag_adapt)

loss_curves = {"GD": [], "标量自适应": [], "对角自适应": []}
th = theta0.copy()
for _ in range(300):
    th = gd_update(th)
    loss_curves["GD"].append(0.5 * np.sum(a_vec * th ** 2))
th = theta0.copy()
for _ in range(300):
    th = scalar_adapt(th)
    loss_curves["标量自适应"].append(0.5 * np.sum(a_vec * th ** 2))
th = theta0.copy()
for _ in range(300):
    th = diag_adapt(th)
    loss_curves["对角自适应"].append(0.5 * np.sum(a_vec * th ** 2))

# ---------------- 3. 符号流与它的 epsilon 光滑化 ----------------
# 逐分量取 gamma_i = gamma_tilde/|g_i| 后，更新变成 theta <- theta - gamma_tilde*sign(g)。
# 在 g=0 处右端不连续，于是轨迹只会在极小点两侧以幅度 gamma_tilde 抖动，永不停下。
# 把 |g| 换成 |g|+eps 后 0 才成为不动点，但要求 eps > gamma_tilde*a/2（局部稳定性）。
gamma_t, a1, x_start = 0.05, 1.0, 1.03
eps_list = [0.0, 1e-3, 1e-2, 1e-1]
nstep = 20000
amp, final_val, hit_steps = [], [], []
for eps in eps_list:
    x = x_start
    tr = []
    for _ in range(nstep):
        gg = a1 * x
        x = x - gamma_t * gg / (abs(gg) + eps)
        tr.append(x)
    tr = np.array(tr)
    amp.append(tr[-100:].max() - tr[-100:].min())
    final_val.append(tr[-1])
    idx = np.where(np.abs(tr) < 1e-3)[0]
    hit_steps.append(int(idx[0] + 1) if len(idx) else -1)
eps_star = gamma_t * a1 / 2

print("=== 局部截断误差 ===")
print("log-log 斜率 %.6f（理论 2）" % slope_err)
print("gamma=1e-3 时误差 %.6e，gamma|L'|=%.6e，比值 %.6f"
      % (np.interp(1e-3, gammas, err_euler), 1e-3 * a * 1.0,
         np.interp(1e-3, gammas, err_euler) / (1e-3 * a * 1.0)))
print("比值最大值 %.6f" % ratio.max())
print("=== 病态二次函数 a=%s，tol=%.2f ===" % (a_vec, tol))
print("收敛步数：GD %d，标量自适应 %d，对角自适应 %d"
      % (steps_gd, steps_scalar, steps_diag))
print("步数比 GD/对角 %.3f" % (steps_gd / steps_diag))
print("300 步后损失：GD %.6e，标量 %.6e，对角 %.6e"
      % (loss_curves["GD"][-1], loss_curves["标量自适应"][-1],
         loss_curves["对角自适应"][-1]))
diag_curve = np.array(loss_curves["对角自适应"])
print("对角曲线：最小值 %.6e（第 %d 步），末两步 %.6e / %.6e"
      % (diag_curve.min(), int(np.argmin(diag_curve) + 1),
         diag_curve[-2], diag_curve[-1]))
print("=== 符号流及其 eps 光滑化（a=%.1f, gamma=%.2f, 起点 %.2f）==="
      % (a1, gamma_t, x_start))
for eps, am, fv, hs in zip(eps_list, amp, final_val, hit_steps):
    print("eps=%.0e：末段抖幅 %.6f，终值 %.6f，首次 |x|<1e-3 的步数 %d"
          % (eps, am, fv, hs))
print("稳定性阈值 eps* = gamma*a/2 = %.6f" % eps_star)

# ---------------- 4. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.loglog(gammas, err_euler, "o-", ms=3, label="欧拉局部误差实测")
ax.loglog(gammas, gammas * abs(a * x), "--", label="$\\gamma|L'|$")
ax.set_xlabel("步长 $\\gamma$")
ax.set_ylabel("$|x_{\\mathrm{exact}}-x_{\\mathrm{Euler}}|$")
ax.set_title("截断误差 $O(\\gamma^2)$，尺度是 $\\gamma|L'|$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
for name, curve in loss_curves.items():
    ax.semilogy(curve, lw=1.4, label=name)
ax.annotate("对角：第 10 步到 $10^{-22}$，\n随后在 0 附近以幅度 $\\tilde\\gamma$ 抖动",
            xy=(9, 1e-18), xytext=(55, 1e-9), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_xlabel("迭代步数")
ax.set_ylabel("损失 $L(\\theta)$")
ax.set_title("病态二次函数 $a=(100,1,0.01)$ 上的收敛")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
labels = ["eps=0", "eps=1e-3", "eps=1e-2", "eps=1e-1"]
bars = ax.bar(labels, amp, color=["#c44e52", "#dd8452", "#4c72b0", "#55a868"])
ax.axhline(2 * gamma_t, ls=":", color="gray", lw=0.9, label="$2\\gamma$（无不动点）")
ax.axhline(0.0, color="black", lw=0.5)
ax.set_yscale("symlog", linthresh=1e-3)
ax.set_ylabel("末段抖动幅度")
ax.set_title("$\\epsilon$ 超过 $\\gamma a/2=%.3f$ 才把 0 变成稳定不动点" % eps_star)
for b, v in zip(bars, amp):
    ax.text(b.get_x() + b.get_width() / 2, max(v, 1e-4) * 1.5, "%.4f" % v,
            ha="center", fontsize=8)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_05_06_adaptive_lr_ode.png", dpi=150)
print("图已保存：fig_05_06_adaptive_lr_ode.png")
