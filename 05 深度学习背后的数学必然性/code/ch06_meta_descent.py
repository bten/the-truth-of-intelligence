"""验证 learn2learn (arXiv:2008.12284) 的数学核心：可微优化与元下降 (meta-descent)。

learn2learn 的统一抽象是"把优化步本身当成可微函数"：内层用某个更新规则
    θ' = θ - η ∇L(θ)
外层对更新规则的参数（如学习率 η）求梯度——即 supergradient / hypergradient：
    dL(θ')/dη = ∂L/∂θ' · dθ'/dη = -∇L(θ')·∇L(θ)   （单步、标量 η）
这就是"学习优化算法"的数学基础。

本脚本纯 NumPy 验证（二次目标族 + 标量/对角学习率）：
1. 单步 hypergradient 的解析式与有限差分核验一致；
2. 元学习到的标量学习率 η 逼近二次族的最优步长 1/L（L 为曲率上界）；
3. 元学习的对角学习率（每个维度独立 η_i）比标量 η 收敛更快——
   印证"优化器的结构要与问题的曲率结构匹配"这一必然性。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(9)

# 二次目标族：L(θ)=0.5 (θ-a)^T H (θ-a)，H 对角、曲率各维不同
D = 5
curvatures = np.array([0.2, 0.5, 1.0, 2.0, 4.0])
tasks = []
for _ in range(10):
    a = rng.normal(0, 2, D)
    H = np.diag(curvatures * rng.uniform(0.8, 1.2, D))
    tasks.append((a, H))

def loss(theta, task):
    a, H = task
    d = theta - a
    return 0.5 * d @ H @ d

def grad(theta, task):
    a, H = task
    return H @ (theta - a)

def step(theta, task, eta):
    """eta 可为标量或逐维向量"""
    return theta - eta * grad(theta, task)

def meta_loss_scalar(eta):
    return np.mean([loss(np.zeros(D) + step(np.zeros(D), task, eta), task) for task in tasks])

def meta_loss_diag(eta_vec):
    return np.mean([loss(step(np.zeros(D), task, eta_vec), task) for task in tasks])

# ---- 验证 1：单步 hypergradient 解析式 vs 有限差分 ----
a, H = tasks[0]
theta0 = np.ones(D) * 0.5
eta0 = 0.25
# 单步：θ' = θ0 - η g0，dθ'/dη = -g0；dL/dη = ∇L(θ')·(-g0)
g0 = grad(theta0, (a, H))
theta1 = step(theta0, (a, H), eta0)
hyper_analytic = -grad(theta1, (a, H)) @ g0
eps = 1e-6
hyper_fd = (loss(step(theta0, (a, H), eta0 + eps), (a, H)) -
            loss(step(theta0, (a, H), eta0 - eps), (a, H))) / (2 * eps)
print("=== 单步 hypergradient 核验 ===")
print(f"解析式 -∇L(θ')·∇L(θ) = {hyper_analytic:.6f}")
print(f"有限差分              = {hyper_fd:.6f}  (差={abs(hyper_analytic-hyper_fd):.2e})")

# ---- 全局最优标量 η（对二次族，θ0=0）----
# θ' = -η g0 = η H a；L(η)=E[0.5(ηHa-a)^T H(ηHa-a)]
# dL/dη=0 给出 η* = E[a^T H^2 a] / E[a^T H^3 a]
num = np.mean([task[0] @ task[1] @ task[1] @ task[0] for task in tasks])
den = np.mean([task[0] @ task[1] @ task[1] @ task[1] @ task[0] for task in tasks])
eta_opt = num / den
print(f"\n二次族最优标量 η* = {eta_opt:.4f} (曲率范围 [{curvatures.min()},{curvatures.max()}], 1/L={1/curvatures.max():.4f})")

# ---- 验证 2：元学习标量学习率 ----
eta_s = 0.05
hist_s = []
for _ in range(600):
    eps = 1e-6
    g = (meta_loss_scalar(eta_s + eps) - meta_loss_scalar(eta_s - eps)) / (2 * eps)
    eta_s -= 0.0008 * g
    eta_s = float(np.clip(eta_s, 1e-4, 1.0))
    hist_s.append(meta_loss_scalar(eta_s))
print(f"元学习标量 η 收敛到 {eta_s:.4f} (理论 η*={eta_opt:.4f}), 元损失 {hist_s[-1]:.6f}")

# ---- 验证 3：元学习对角学习率 ----
eta_d = np.ones(D) * 0.05
hist_d = []
for _ in range(6000):
    g = np.zeros(D)
    for i in range(D):
        e = np.zeros(D); e[i] = 1e-6
        g[i] = (meta_loss_diag(eta_d + e) - meta_loss_diag(eta_d - e)) / (2e-6)
    eta_d -= 0.0008 * g
    eta_d = np.clip(eta_d, 1e-4, 6.0)
    hist_d.append(meta_loss_diag(eta_d))
print(f"元学习对角 η = {np.round(eta_d, 4)}")
print(f"各维理论最优 1/H_ii ≈ {np.round(1/curvatures, 4)}")
print(f"标量元损失 {hist_s[-1]:.6f} vs 对角元损失 {hist_d[-1]:.6f}  (对角应更低)")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
etas = np.linspace(0.01, 0.5, 100)
ax.plot(etas, [meta_loss_scalar(e) for e in etas], 'b-', lw=2)
ax.axvline(eta_opt, color='r', ls='--', label=f'理论 η*={eta_opt:.3f}')
ax.axvline(eta_s, color='g', ls=':', label=f'元学习 η={eta_s:.3f}')
ax.set_title('标量学习率的元损失'); ax.set_xlabel('η'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ax.semilogy(hist_s, label='标量 η'); ax.semilogy(hist_d, label='对角 η')
ax.set_title('元损失下降'); ax.set_xlabel('元迭代步'); ax.legend(fontsize=9); ax.grid(alpha=0.3, which='both')

ax = axes[2]
ax.bar(np.arange(D), eta_d, alpha=0.7, label='元学习对角 η_i')
ax.plot(np.arange(D), 1 / curvatures, 'ro-', label='理论 1/H_ii')
ax.set_title('对角学习率匹配曲率'); ax.set_xlabel('维度'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_05_06_meta_descent.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
