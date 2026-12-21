# -*- coding: utf-8 -*-
"""ch04_master_equation.py

核验“从马尔科夫过程到主方程”的三件事：
1. Chapman-Kolmogorov 方程给出的半群性质 P(t+s) = P(t)P(s)；
2. 跃迁核在 eps -> 0 时展开 P(eps) = I + eps*Q + O(eps^2)，由此得到主方程；
3. Kramers-Moyal 系数 D1 = -x, D2 = 1 以及对应的 Fokker-Planck 稳态 N(0,1)。

环境：Python 3.9，numpy + matplotlib。
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261006)


# ----------------------------------------------------------------------------
# 1. 连续时间生灭链的生成元 Q（列和为 0：dp/dt = Q p）
# ----------------------------------------------------------------------------
def birth_death_generator(up, down):
    n = len(up) + 1
    Q = np.zeros((n, n))
    for i in range(n - 1):
        Q[i, i + 1] = down[i]      # 从 i+1 跳到 i
        Q[i + 1, i] = up[i]        # 从 i 跳到 i+1
    for i in range(n):
        Q[i, i] = -np.sum(Q[:, i])
    return Q


def expm_generator(Q, t):
    """用特征分解计算 exp(Q t)（Q 可对角化）。"""
    w, V = np.linalg.eig(Q)
    return np.real(V @ np.diag(np.exp(w * t)) @ np.linalg.inv(V))


Q = birth_death_generator(np.array([1.0, 2.0]), np.array([0.5, 1.5]))
n_state = Q.shape[0]
p0 = np.array([1.0, 0.0, 0.0])

# --- Chapman-Kolmogorov: P(t+s) = P(t) P(s) ---
ck_err = 0.0
for t in (0.05, 0.3, 1.0, 2.5):
    for s in (0.05, 0.7, 1.9):
        Pt = expm_generator(Q, t)
        Ps = expm_generator(Q, s)
        Pts = expm_generator(Q, t + s)
        ck_err = max(ck_err, np.max(np.abs(Pts - Pt @ Ps)))

# 转移矩阵的列和为 1、元素非负
P2 = expm_generator(Q, 2.0)
col_sum_err = np.max(np.abs(P2.sum(axis=0) - 1.0))
min_entry = P2.min()

# --- 小 eps 展开：P(eps) = I + eps Q + eps^2 Q^2/2 + ... ---
eps_list = np.array([1e-1, 1e-2, 1e-3, 1e-4])
first_order_err = []
second_order_err = []
for eps in eps_list:
    Peps = expm_generator(Q, eps)
    W_est = (Peps - np.eye(n_state)) / eps
    first_order_err.append(np.max(np.abs(W_est - Q)))
    residual = Peps - np.eye(n_state) - eps * Q
    second_order_err.append(np.max(np.abs(residual / eps ** 2 - 0.5 * Q @ Q)))
first_order_err = np.array(first_order_err)
second_order_err = np.array(second_order_err)

# 主方程：RK4 数值积分 dp/dt = Q p，与矩阵指数比较
T_end, dt = 3.0, 1e-3
steps = int(round(T_end / dt))
p = p0.copy()


def rhs(p):
    return Q @ p


for _ in range(steps):
    k1 = rhs(p)
    k2 = rhs(p + 0.5 * dt * k1)
    k3 = rhs(p + 0.5 * dt * k2)
    k4 = rhs(p + dt * k3)
    p = p + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

p_exact = expm_generator(Q, T_end) @ p0
ode_err = np.max(np.abs(p - p_exact))
prob_drift = abs(p.sum() - 1.0)

# --- 主方程守恒：任意时刻概率总和为 1 ---
mass_error = 0.0
traj = []
for k in range(61):
    t = 3.0 * k / 60.0
    pt = expm_generator(Q, t) @ p0
    traj.append(pt)
    mass_error = max(mass_error, abs(pt.sum() - 1.0))
traj = np.array(traj)

# ----------------------------------------------------------------------------
# 2. Kramers-Moyal 系数：OU 过程 dX = -X dt + sqrt(2) dW
# ----------------------------------------------------------------------------
x0 = 0.7
n_samp = 2000000
km_rows = []
for tau in (1e-1, 1e-2, 1e-3):
    dX = -x0 * tau + np.sqrt(2.0 * tau) * rng.standard_normal(n_samp)
    D1 = np.mean(dX) / tau
    D2 = np.mean(dX ** 2) / (2.0 * tau)
    D3 = np.mean(dX ** 3) / (6.0 * tau)
    km_rows.append((tau, D1, D2, D3))

# 精确转移密度：均值 x0 e^{-t}，方差 1 - e^{-2t}
t_ou = 6.0
mean_th = x0 * np.exp(-t_ou)
var_th = 1.0 - np.exp(-2.0 * t_ou)

n_sim, n_step = 1200000, 1500
dt_ou = t_ou / n_step
x = np.full(n_sim, x0)
a = np.exp(-dt_ou)
b = np.sqrt(1.0 - np.exp(-2.0 * dt_ou))
for _ in range(n_step):
    x = a * x + b * rng.standard_normal(n_sim)

sim_mean = x.mean()
sim_var = x.var()
# 直方图与稳态密度 N(0,1) 的最大偏差（稳态方差 -> 1）
hist, edges = np.histogram(x, bins=120, range=(-4.0, 4.0), density=True)
centers = 0.5 * (edges[1:] + edges[:-1])
pdf = np.exp(-0.5 * centers ** 2) / np.sqrt(2.0 * np.pi)
hist_err = np.max(np.abs(hist - pdf))

# 稳态：生成元的零空间与细致平衡
w, V = np.linalg.eig(Q)
idx = np.argmin(np.abs(w))
pi = np.real(V[:, idx])
pi = pi / pi.sum()
stationary_residual = np.max(np.abs(Q @ pi))

# ----------------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------------
print("=== ch04_master_equation.py ===")
print("[CK] max|P(t+s)-P(t)P(s)| = %.3e" % ck_err)
print("[转移矩阵] 列和误差 = %.3e, 最小元素 = %.3e" % (col_sum_err, min_entry))
print("[一阶展开] eps, max|(P-I)/eps-Q|:")
for eps, e in zip(eps_list, first_order_err):
    print("    eps=%.0e  err=%.3e" % (eps, e))
print("[二阶展开] eps, max|(P-I-eps Q)/eps^2-Q^2/2|:")
for eps, e in zip(eps_list, second_order_err):
    print("    eps=%.0e  err=%.3e" % (eps, e))
print("[主方程] RK4 与 exp(Qt) 偏差 = %.3e, 概率漂移 = %.3e" % (ode_err, prob_drift))
print("[守恒] 轨迹上 max|sum p - 1| = %.3e" % mass_error)
print("[KM] x0=%.1f 处系数（理论 D1=-0.7, D2=1, D3=0）:" % x0)
for tau, D1, D2, D3 in km_rows:
    print("    tau=%.0e  D1=%.6f  D2=%.6f  D3=%.6f" % (tau, D1, D2, D3))
print("[OU] 模拟均值 = %.4f (理论 %.4f), 方差 = %.4f (理论 %.4f)"
      % (sim_mean, mean_th, sim_var, var_th))
print("[OU] 稳态直方图与 N(0,1) 最大密度偏差 = %.3e" % hist_err)
print("[稳态] Q pi 残差 = %.3e, pi = %s" % (stationary_residual, np.round(pi, 6)))

# ----------------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))

ax = axes[0, 0]
s_grid = np.linspace(0.05, 2.0, 40)
err_curve = [np.max(np.abs(expm_generator(Q, 0.7 + s) - expm_generator(Q, 0.7) @ expm_generator(Q, s)))
             for s in s_grid]
ax.semilogy(s_grid, np.maximum(err_curve, 1e-18), color="navy", lw=2)
ax.set_title("Chapman-Kolmogorov 半群 $P(t+s)=P(t)P(s)$", fontsize=12)
ax.set_xlabel("$s$", fontsize=11)
ax.set_ylabel("最大绝对偏差", fontsize=11)
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
t_grid = np.linspace(0.0, 3.0, 61)
for i in range(n_state):
    ax.plot(t_grid, traj[:, i], lw=2, label="状态 %d" % (i + 1))
ax.plot(t_grid[::15], traj[::15, :], "ko", ms=4, label="RK4 节点")
ax.set_title("主方程 $dp/dt=Qp$ 的解（线：矩阵指数）", fontsize=12)
ax.set_xlabel("时间 $t$", fontsize=11)
ax.set_ylabel("概率 $p_i(t)$", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
taus = np.array([r[0] for r in km_rows])
D1s = np.array([r[1] for r in km_rows])
D2s = np.array([r[2] for r in km_rows])
ax.loglog(taus, np.abs(D1s + x0), "o-", color="crimson", label="$|D_1-(-x)|$")
ax.loglog(taus, np.abs(D2s - 1.0), "s-", color="seagreen", label="$|D_2-1|$")
ax.loglog(taus, taus, "k--", lw=1, label="斜率 1 参考线")
ax.set_title("Kramers-Moyal 系数的 $O(\\tau)$ 收敛", fontsize=12)
ax.set_xlabel("时间步 $\\tau$", fontsize=11)
ax.set_ylabel("与理论值偏差", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, which="both")

ax = axes[1, 1]
ax.hist(x, bins=120, range=(-4, 4), density=True, color="steelblue",
        alpha=0.55, label="SDE 模拟 ($10^6$ 条)")
ax.plot(centers, pdf, "r--", lw=2.2, label="稳态 $\\mathcal{N}(0,1)$")
ax.set_title("Fokker-Planck 稳态：$D_1=-x,\\ D_2=1$", fontsize=12)
ax.set_xlabel("$x$", fontsize=11)
ax.set_ylabel("概率密度", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(OUT, "fig_01_04_master_equation.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print("[图片] 已保存:", fig_path)
