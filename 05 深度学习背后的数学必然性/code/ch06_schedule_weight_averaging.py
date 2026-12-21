# -*- coding: utf-8 -*-
"""
第6.14节验证代码：步长调度与权重平均

验证：
1. 加权平均转换恒等式；
2. 等权平均等价于线性衰减的学习率（因子 1-t/T）；
3. EMA 等价于窗口约 1/(1-γ) 的线性衰减；
4. 凸二次型上，常数学习率 + EMA 与线性衰减终点的表现接近，而等权平均较差。
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(2026)


# ============================================================
# 1. 恒等式验证
# ============================================================
T = 30
q = rng.normal(size=T)
v = rng.uniform(0.2, 2.0, size=T)
w = rng.uniform(0.2, 2.0, size=T)
v_suf = np.array([v[k:].sum() for k in range(T)])
w_suf = np.array([w[k:].sum() for k in range(T)])

lhs = np.sum(v * q) / v_suf[0]
rhs = np.sum(w * q) / w_suf[0]
for k in range(T - 1):
    coef = v_suf[k + 1] / w_suf[k + 1] - v_suf[k] / w_suf[k]
    rhs += coef * np.sum(w[k + 1:] * (q[k + 1:] - q[k])) / v_suf[0]
print(f"[1] 加权平均恒等式最大误差：{abs(lhs - rhs):.2e}")

# ============================================================
# 2 & 4. 凸二次型上的三种策略
# ============================================================
d = 20
Qmat, _ = np.linalg.qr(rng.normal(size=(d, d)))
eigs = np.logspace(0, np.log10(20), d)
A = Qmat @ np.diag(eigs) @ Qmat.T
theta_star = rng.normal(size=d) * 0.1
Lmax = eigs.max()
eta0 = 1.5 / Lmax
T_train = 400


def quad_loss(theta):
    delta = theta - theta_star
    return 0.5 * delta @ A @ delta


def run(strategy, seed):
    r = np.random.default_rng(seed)
    theta = rng.normal(size=d) * 0.5
    mu = theta.copy()
    theta_sum = np.zeros(d)
    for t in range(1, T_train + 1):
        g = A @ (theta - theta_star) + 0.05 * r.normal(size=d)
        if strategy == "const":
            eta = eta0
            theta = theta - eta * g
            theta_sum += theta
        elif strategy == "decay":
            eta = eta0 * (1 - (t - 1) / T_train)
            theta = theta - eta * g
        elif strategy == "ema":
            eta = eta0
            theta = theta - eta * g
            c = 3e-2
            mu = (1 - c) * mu + c * theta
    if strategy == "const":
        return quad_loss(theta), quad_loss(theta_sum / T_train)
    if strategy == "decay":
        return quad_loss(theta), None
    return None, quad_loss(mu)


seeds = range(30)
const_last, const_avg, decay_last, ema_last = [], [], [], []
for s in seeds:
    a, b = run("const", s)
    const_last.append(a)
    const_avg.append(b)
    decay_last.append(run("decay", s)[0])
    ema_last.append(run("ema", s)[1])

print(f"[2] 终点损失（30 次平均）：常数LR终点 {np.mean(const_last):.4e}，"
      f"常数LR+等权平均 {np.mean(const_avg):.4e}，线性衰减终点 {np.mean(decay_last):.4e}，"
      f"常数LR+EMA {np.mean(ema_last):.4e}")

# ============================================================
# 3. 衰减因子的解析形状
# ============================================================
ts = np.arange(1, T_train + 1)
equal_factor = 1 - ts / T_train
gammas = [0.99, 0.995, 0.999]
ema_factors = {g: (1 - g ** (T_train - ts)) / (1 - g ** T_train) for g in gammas}

# ============================================================
# 绘图
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

ax = axes[0]
labels = ["常数LR\n终点", "常数LR\n+等权平均", "线性衰减\n终点", "常数LR\n+EMA"]
values = [np.mean(const_last), np.mean(const_avg), np.mean(decay_last), np.mean(ema_last)]
colors = ["tab:gray", "tab:red", "tab:blue", "tab:green"]
bars = ax.bar(labels, values, color=colors, alpha=0.85)
ax.set_yscale("log")
ax.set_ylabel("终点损失（对数坐标）")
ax.set_title("(A) 权重平均 ≈ 隐式学习率衰减")
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2e}",
            ha="center", fontsize=8)
ax.grid(True, alpha=0.3, axis="y")

ax = axes[1]
ax.plot(ts, equal_factor, lw=2, label="等权平均：1-t/T")
for g in gammas:
    ax.plot(ts, ema_factors[g], lw=2, label=f"EMA γ={g}")
ax.set_xlabel("训练步 t")
ax.set_ylabel("等效衰减因子 v_{t+1:T}/v_{1:T}")
ax.set_title("(B) 平均权重 → 等效 LR 衰减")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

ax = axes[2]
gs = np.linspace(0.98, 0.9999, 200)
ax.plot(gs, 1 / (1 - gs), lw=2, color="tab:purple")
ax.set_xlabel("EMA 衰减率 γ")
ax.set_ylabel("等效平均窗口 1/(1-γ)")
ax.set_yscale("log")
ax.set_title("(C) EMA 的记忆窗口")
ax.grid(True, alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_05_06_schedule_weight_avg.png", dpi=150, bbox_inches="tight")
plt.show()
