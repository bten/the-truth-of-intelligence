# -*- coding: utf-8 -*-
"""
六个派生优化器：同一更新规则上的六种可交换变换
（苏剑林《6个派生优化器的简单介绍及其实现》 https://spaces.ac.cn/archives/7094）

任何优化器都可写成
    g_t = grad L(theta_t),  h_t = f(g_{<=t}),  theta_{t+1} = theta_t - gamma h_t.
六个"派生"技巧都只改这一行的某一处：
    权重衰减     theta <- theta - gamma h - gamma*lambda*theta
    层自适应     h <- h * ||theta|| / ||h||          （Adam 上即 LAMB）
    分段线性 LR  gamma <- gamma * rho_t
    梯度累积     用若干微批的均值代替整批梯度
    Lookahead    每 k 步把快权重拉回慢权重：Theta <- Theta + alpha(theta-Theta)
    Lazy         只更新本步真正出现的 embedding 行

本脚本在同一组分层二次目标上逐项核验它们的代数后果（不做计时）。
运行：python ch06_derived_optimizers.py
"""

import os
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

rng = np.random.default_rng(7094)
out_dir = os.path.dirname(os.path.abspath(__file__))

# 4 个"层"，每层 16 维；曲率跨两个数量级，最优点均为 0
D, L = 16, 4
CURV = np.array([0.1, 1.0, 10.0, 100.0])
THETA0 = rng.normal(size=(L, D))


def grad(theta):
    return CURV[:, None] * theta


def loss(theta):
    return 0.5 * np.sum(CURV[:, None] * theta ** 2)


def adam_runs(eta=0.01, lam=0.1, steps=400, coupled=True, beta1=0.9, beta2=0.999):
    """Adam + 权重衰减：coupled 把 lambda*theta 加进梯度，否则解耦更新。"""
    th = THETA0.copy()
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    traj = []
    for t in range(1, steps + 1):
        g = grad(th)
        if coupled:
            g = g + lam * th
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        mhat = m / (1 - beta1 ** t)
        vhat = v / (1 - beta2 ** t)
        u = mhat / (np.sqrt(vhat) + 1e-8)
        th = th - eta * u
        if not coupled:
            th = th - eta * lam * th
        traj.append(np.linalg.norm(th))
    return th, np.array(traj)


# ----------------------------------------------------------------------
# 1. 权重衰减：SGD 上 coupled 与 decoupled 严格相同；Adam 上不同
# ----------------------------------------------------------------------
def sgd_run(lam, coupled, eta=0.01, steps=200):
    th = THETA0.copy()
    for _ in range(steps):
        if coupled:
            th = th - eta * (grad(th) + lam * th)
        else:
            th = th - eta * grad(th) - eta * lam * th
    return th


sgd_c = sgd_run(0.1, True)
sgd_d = sgd_run(0.1, False)
sgd_diff = np.max(np.abs(sgd_c - sgd_d))

adam_c, traj_c = adam_runs(coupled=True)
adam_d, traj_d = adam_runs(coupled=False)
adam_diff = np.max(np.abs(adam_c - adam_d))

# ----------------------------------------------------------------------
# 2. 层自适应：不缩放时各层相对更新量差异很大，缩放后恒等于 eta
# ----------------------------------------------------------------------
def adam_unit_direction(theta, steps=1):
    """走一步 Adam，返回原始更新方向 u = m_hat/(sqrt(v_hat)+eps)。"""
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    g = grad(theta)
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g ** 2
    return m / (1 - 0.9) / (np.sqrt(v / (1 - 0.999)) + 1e-8)


u = adam_unit_direction(THETA0)
raw_rel = np.linalg.norm(0.01 * u, axis=1) / np.linalg.norm(THETA0, axis=1)
lamb_rel = np.linalg.norm(0.01 * u * (np.linalg.norm(THETA0, axis=1) /
                                      np.linalg.norm(u, axis=1))[:, None], axis=1) \
    / np.linalg.norm(THETA0, axis=1)
raw_cv = raw_rel.std() / raw_rel.mean()
lamb_cv = lamb_rel.std() / lamb_rel.mean()

# ----------------------------------------------------------------------
# 3. 分段线性学习率：warmup 100 步，随后 900 步线性降到 0
# ----------------------------------------------------------------------


def rho(t):
    if t <= 100:
        return t / 100.0
    return max(0.0, 1.0 - (t - 100) / 900.0)


rho_vals = np.array([rho(t) for t in range(1, 1001)])
rho_area = rho_vals.sum()
rho_points = [rho(50), rho(100), rho(550), rho(1000)]

# ----------------------------------------------------------------------
# 4. 梯度累积：完整批均值 vs 微批均值；最后一批不整除时有系统偏差
# ----------------------------------------------------------------------
N, MICRO = 60, 8
A = rng.normal(size=(N, 12))
Y = rng.normal(size=N)
theta = rng.normal(size=12)


def per_sample_grad(theta, idx):
    r = A[idx] @ theta - Y[idx]
    return r[:, None] * A[idx]


full_g = per_sample_grad(theta, np.arange(N)).mean(axis=0)
sizes = [len(ix) for ix in np.array_split(np.arange(N), MICRO)]
batch_means = [per_sample_grad(theta, ix).mean(axis=0)
               for ix in np.array_split(np.arange(N), MICRO)]
acc_correct = sum(s * bm for s, bm in zip(sizes, batch_means)) / N
acc_naive = np.mean(batch_means, axis=0)
acc_err = np.linalg.norm(acc_correct - full_g) / np.linalg.norm(full_g)
naive_err = np.linalg.norm(acc_naive - full_g) / np.linalg.norm(full_g)

# ----------------------------------------------------------------------
# 5. Lookahead：慢权重是快权重的几何加权平均，初值残余 (1-alpha)^m
# ----------------------------------------------------------------------
def lookahead_run(k=5, alpha=0.5, eta=0.01, steps=200):
    th = THETA0.copy()
    slow = th.copy()
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    base_steps, la_steps = [], []
    slow_updates = 0
    for t in range(1, steps + 1):
        prev = th.copy()
        g = grad(th)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        th = th - eta * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if t % k == 0:
            slow = slow + alpha * (th - slow)
            th = slow.copy()
            slow_updates += 1
        la_steps.append(np.linalg.norm(th - prev))
        # 同一步不含 Lookahead 的位移
        base_steps.append(np.linalg.norm(
            -eta * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)))
    return slow, slow_updates, np.array(la_steps), np.array(base_steps)


slow, slow_updates, la_steps, base_steps = lookahead_run()
residual_weight = (1 - 0.5) ** slow_updates
step_ratio = la_steps.mean() / base_steps.mean()

# ----------------------------------------------------------------------
# 6. Lazy：稀疏梯度下，稠密 Adam 会让未触碰的行因动量衰减而漂移
# ----------------------------------------------------------------------
ROWS, DIM, SPARSE = 128, 16, 4
E0 = rng.normal(scale=0.1, size=(ROWS, DIM))


def dense_adam_sparse(steps=100, eta=0.01):
    E = E0.copy()
    m = np.zeros_like(E)
    v = np.zeros_like(E)
    last_val = E0.copy()
    last_step = -np.ones(ROWS)
    for t in range(1, steps + 1):
        idx = rng.choice(ROWS, size=SPARSE, replace=False)
        last_val[idx] = E[idx]
        last_step[idx] = t
        g = np.zeros_like(E)
        g[idx] = E[idx]
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        E = E - eta * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return E, last_val, last_step


dense_E, last_val, last_step = dense_adam_sparse()
gap = 100 - last_step
stale = (gap >= 10) & (last_step > 0)
dense_drift = np.max(np.abs(dense_E[stale] - last_val[stale]))
stale_count = int(stale.sum())
dense_work = ROWS * DIM
lazy_work = SPARSE * DIM
work_ratio = dense_work / lazy_work

# ----------------------------------------------------------------------
# 打印
# ----------------------------------------------------------------------
print("=== 权重衰减：SGD 严格等价，Adam 不等价 ===")
print("SGD  coupled vs decoupled max|dtheta| = %.3e" % sgd_diff)
print("Adam coupled 最终 ||theta|| = %.6f" % np.linalg.norm(adam_c))
print("Adam decoupled 最终 ||theta|| = %.6f" % np.linalg.norm(adam_d))
print("Adam 两条轨迹 max|dtheta| = %.6f" % adam_diff)

print("\n=== 层自适应（LAMB 的缩放因子） ===")
print("原始相对更新量 = " + ", ".join("%.6f" % x for x in raw_rel))
print("缩放后相对更新量 = " + ", ".join("%.6f" % x for x in lamb_rel))
print("变异系数：原始 %.6f，缩放后 %.6f" % (raw_cv, lamb_cv))

print("\n=== 分段线性学习率 ===")
print("rho(50/100/550/1000) = " + ", ".join("%.6f" % x for x in rho_points))
print("1000 步累计 rho = %.6f（等效满学习率步数）" % rho_area)

print("\n=== 梯度累积 ===")
print("按样本数加权 vs 整批：相对误差 %.3e" % acc_err)
print("按微批等权平均 vs 整批：相对误差 %.6f" % naive_err)

print("\n=== Lookahead ===")
print("200 步 / k=5 的慢权重更新次数 = %d" % slow_updates)
print("初值残余权重 (1-alpha)^m = %.3e" % residual_weight)
print("平均单步位移：Lookahead %.6f，基础 Adam %.6f，比值 %.6f"
      % (la_steps.mean(), base_steps.mean(), step_ratio))

print("\n=== Lazy 优化器 ===")
print("距上次被触碰 >=10 步的行数 = %d / %d" % (stale_count, ROWS))
print("稠密 Adam 在这些行上的最大残余漂移 = %.3e" % dense_drift)
print("稠密/Lazy 的更新元素数 = %d / %d，比值 %.6f"
      % (dense_work, lazy_work, work_ratio))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

ax = axes[0, 0]
x = np.arange(L)
ax.bar(x - 0.2, raw_rel, width=0.4, label="原始 Adam", color="#4C72B0")
ax.bar(x + 0.2, lamb_rel, width=0.4, label="层自适应（LAMB）", color="#DD8452")
ax.set_xticks(x)
ax.set_xticklabels(["层 0\nc=0.1", "层 1\nc=1", "层 2\nc=10", "层 3\nc=100"])
ax.set_ylabel(r"$\|\Delta\theta_l\|/\|\theta_l\|$")
ax.set_title("层自适应把各层相对更新量拉平")
ax.legend()
ax.grid(alpha=0.3, axis="y")

ax = axes[0, 1]
ax.plot(traj_c, label="Adam + L2（coupled）", color="#C44E52")
ax.plot(traj_d, label="AdamW（decoupled）", color="#55A868")
ax.set_xlabel("步数")
ax.set_ylabel(r"$\|\theta_t\|$")
ax.set_title("自适应优化器上两种权重衰减不再等价")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.plot(la_steps, lw=0.8, label="Lookahead 单步位移", color="#8172B3")
ax.plot(base_steps, lw=0.8, alpha=0.6, label="基础 Adam 单步位移", color="#937860")
ax.set_xlabel("步数")
ax.set_ylabel(r"$\|\theta_{t+1}-\theta_t\|$")
ax.set_title("Lookahead 每 5 步拉回慢权重")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(np.arange(1, 1001), rho_vals, color="#DA8BC3")
ax.fill_between(np.arange(1, 1001), 0, rho_vals, alpha=0.25, color="#DA8BC3")
ax.set_xlabel("步数")
ax.set_ylabel(r"$\rho_t$")
ax.set_title("分段线性学习率：面积 = 等效满学习率步数 %.0f" % rho_area)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_06_derived_optimizers.png"), dpi=150)
print("\n图已保存：fig_05_06_derived_optimizers.png")
