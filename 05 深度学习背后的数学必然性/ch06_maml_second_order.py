"""验证 Model-Agnostic Meta-Learning (MAML, Finn 等 ICML 2017) 的数学核心。

MAML 的元目标是"经过一步内循环更新后的任务损失"：
    min_θ  Σ_t  L_t( θ - α ∇_θ L_t(θ) )
对 θ 求元梯度时，梯度必须穿过内层更新，于是出现二阶导（Hessian-vector）：
    ∇_θ L_t(θ') = (I - α ∇²_θ L_t(θ)) ∇_θ' L_t(θ') |_{θ'=θ-α∇L_t(θ)}
这就是"元学习 = 梯度的梯度"的由来。

本脚本纯 NumPy 验证（多项式基线性模型 + 正弦回归任务族）：
1. 用有限差分核验元梯度：完整二阶公式 vs 实测差应 ~0；一阶近似（丢 Hessian）有明显误差；
2. 展示 Hessian 修正项随内步 α 增大而增大——α 越大二阶项越不可省；
3. MAML 学到的初始化经一步适应后，元损失低于"所有任务联合平均"的初始化。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(2)

# 任务族：y = sin(ω x + φ)，ω,φ 随机；各任务输入尺度不同 → Hessian 不同（MAML 真正发力处）
D = 4
def features(x):
    return np.stack([np.ones_like(x), x, x ** 2, x ** 3], axis=-1)

def make_task(rng):
    w = rng.uniform(0.5, 2.5); ph = rng.uniform(0, 2 * np.pi)
    scale = rng.uniform(0.5, 1.5)     # 任务各异的输入尺度 → H_t 不同
    xs = np.linspace(-1, 1, 12) * scale
    return features(xs), np.sin(w * xs + ph)

tasks = [make_task(rng) for _ in range(8)]

def loss(theta, X, y):
    return 0.5 * np.mean((X @ theta - y) ** 2)

def grad(theta, X, y):
    return X.T @ (X @ theta - y) / len(y)

def hessian(theta, X, y):
    return X.T @ X / len(y)   # 线性模型 Hessian 与 θ 无关

def inner_update(theta, X, y, alpha):
    return theta - alpha * grad(theta, X, y)

def meta_loss(theta, alpha):
    return np.mean([loss(inner_update(theta, X, y, alpha), X, y) for X, y in tasks])

def meta_grad_full(theta, alpha):
    """完整二阶元梯度：dL_t(θ')/dθ = (I - α H_t) g_t(θ')"""
    total = np.zeros(D)
    for X, y in tasks:
        theta_p = inner_update(theta, X, y, alpha)
        gp = grad(theta_p, X, y)
        H = hessian(theta, X, y)
        total += (np.eye(D) - alpha * H) @ gp
    return total / len(tasks)

def meta_grad_first_order(theta, alpha):
    """一阶近似：丢掉 Hessian 修正项 (I-αH)→I"""
    total = np.zeros(D)
    for X, y in tasks:
        theta_p = inner_update(theta, X, y, alpha)
        total += grad(theta_p, X, y)
    return total / len(tasks)

def numeric_meta_grad(theta, alpha, eps=1e-6):
    g = np.zeros(D)
    for i in range(D):
        e = np.zeros(D); e[i] = eps
        g[i] = (meta_loss(theta + e, alpha) - meta_loss(theta - e, alpha)) / (2 * eps)
    return g

# ---- 验证 1：有限差分核验二阶元梯度 ----
theta0 = rng.normal(0, 0.3, D)
alpha = 0.1
g_full = meta_grad_full(theta0, alpha)
g_fo = meta_grad_first_order(theta0, alpha)
g_num = numeric_meta_grad(theta0, alpha)
print("=== 元梯度核验 (α=0.1) ===")
print(f"完整二阶公式 vs 有限差分 最大差 = {np.abs(g_full-g_num).max():.2e}  (应≈0)")
print(f"一阶近似     vs 有限差分 最大差 = {np.abs(g_fo-g_num).max():.2e}  (明显非零)")

# ---- 验证 2：二阶修正项随 α 增大 ----
print("\n=== Hessian 修正项 ‖αH·g'‖ 随 α 变化 ===")
for a in [0.01, 0.05, 0.1, 0.3]:
    corr = np.linalg.norm(meta_grad_full(theta0, a) - meta_grad_first_order(theta0, a))
    print(f"  α={a:4.2f}: 修正项范数 = {corr:.4f}")

# ---- 验证 3：MAML 初始化 vs 联合平均初始化 ----
def train_meta(theta, alpha, lr=0.05, steps=300):
    hist = []
    for _ in range(steps):
        theta = theta - lr * meta_grad_full(theta, alpha)
        hist.append(meta_loss(theta, alpha))
    return theta, np.array(hist)

theta_meta, hist = train_meta(theta0.copy(), alpha, steps=600)
# 联合 ERM 初始化：直接最小化各任务的平均损失（不做 inner-update）
theta_joint = theta0.copy()
for _ in range(600):
    g_joint = np.mean([grad(theta_joint, X, y) for X, y in tasks], axis=0)
    theta_joint = theta_joint - 0.05 * g_joint

def adapted_loss(theta_init):
    return np.mean([loss(inner_update(theta_init, X, y, alpha), X, y) for X, y in tasks])

def raw_loss(theta_init):
    return np.mean([loss(theta_init, X, y) for X, y in tasks])

print(f"\n=== 一步适应后元损失 (α={alpha}) ===")
print(f"随机初始化     : {adapted_loss(theta0):.4f}")
print(f"联合 ERM 初始化 : {adapted_loss(theta_joint):.4f}")
print(f"MAML 学出的初始化: {adapted_loss(theta_meta):.4f}  (应最小)")
print(f"[对照] 原始(未适应)损失: MAML {raw_loss(theta_meta):.4f} vs ERM {raw_loss(theta_joint):.4f} (ERM 更低, 但 MAML 更利于快速适应)")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.semilogy(hist, 'b-', lw=2)
ax.set_title('MAML 元损失下降'); ax.set_xlabel('元迭代步'); ax.grid(alpha=0.3, which='both')

ax = axes[1]
alphas = np.linspace(0.01, 0.4, 20)
corrs = [np.linalg.norm(meta_grad_full(theta0, a) - meta_grad_first_order(theta0, a)) for a in alphas]
ax.plot(alphas, corrs, 'o-', lw=2, color='tab:red')
ax.set_title('二阶修正项随 α 增长'); ax.set_xlabel('内步 α'); ax.grid(alpha=0.3)

ax = axes[2]
X, y = tasks[0]
xx = np.linspace(-1, 1, 100); Xp = features(xx)
ax.plot(X[:, 1], y, 'ko', label='任务样本')
ax.plot(xx, Xp @ theta0, '--', label='随机初始化')
ax.plot(xx, Xp @ inner_update(theta_meta, X, y, alpha), 'r-', lw=2, label='MAML 一步适应后')
ax.set_title('快速适应'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_05_06_maml_second_order.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
