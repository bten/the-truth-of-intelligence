"""验证 improved_contrastive_divergence 的核心：能量模型配分函数梯度为何必须靠 MCMC 近似。

能量模型 p_theta(x) = exp(-E_theta(x)) / Z_theta，最大似然梯度
    grad_theta log p = -E_{p_theta}[grad_theta E] + E_{p_data}[grad_theta E]
正相（数据分布期望）好算，负相（模型分布期望）因配分函数 Z 不可解而必须采样。
对比散度 CD-k 用短程 Langevin 动力学从数据点出发跑 k 步近似负相：
    x_{t+1} = x_t - (eps/2) grad_x E_theta(x_t) + sqrt(eps) * xi

本脚本纯 NumPy 验证：
1. Langevin 采样高斯能量收敛到目标分布（均值/方差匹配）；
2. CD-k 梯度方向随 k 增大逼近真实 ML 梯度（用可解析的小模型算真梯度）；
3. 只推低能量（无负相）导致能量塌缩——负相是"归一化"的必然要求。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(13)

# ---- 1. Langevin 采样高斯能量 ----
# 目标 p(x) ~ N(mu0, sigma0^2)，能量 E(x) = (x-mu0)^2/(2 sigma0^2)，grad_x E=(x-mu0)/sigma0^2
mu0, sigma0 = 1.0, 0.8


def grad_x_energy(x):
    return (x - mu0) / sigma0 ** 2


def langevin_chain(x0, steps, eps, burn=500):
    x = x0
    samples = []
    for t in range(steps + burn):
        x = x - 0.5 * eps * grad_x_energy(x) + np.sqrt(eps) * rng.normal()
        if t >= burn:
            samples.append(x)
    return np.array(samples)


chains = np.array([langevin_chain(rng.uniform(-5, 5), 2000, eps=0.05) for _ in range(20)])
flat = chains.ravel()
print("=== 1. Langevin 采样收敛 ===")
print(f"目标 N({mu0}, {sigma0}^2); 采样均值 {flat.mean():.4f}, 标准差 {flat.std():.4f}")
print(f"误差: |均值差|={abs(flat.mean()-mu0):.4f}, |标准差差|={abs(flat.std()-sigma0):.4f}")

# ---- 2. CD-k 梯度逼近真实 ML 梯度 ----
# 一维线性能量 E_theta(x) = theta * x^2 / 2（theta>0 归一化，theta<=0 发散）
# 模型 p_theta = N(0, 1/theta)。真 ML 梯度（数据 x~N(0,1)）：
#   -E_model[x^2/2] + E_data[x^2/2] = -1/(2 theta) + 1/2
theta = 2.0
grad_true = -1.0 / (2 * theta) + 0.5


def cd_k_grad(theta, k, n_data=20000, eps=0.1):
    x_data = rng.normal(0, 1, n_data)
    neg = x_data.copy()
    for _ in range(k):
        # E = theta x^2/2, grad_x E = theta x
        neg = neg - 0.5 * eps * (theta * neg) + np.sqrt(eps) * rng.normal(size=n_data)
    return -(neg ** 2).mean() / 2 + (x_data ** 2).mean() / 2


print("\n=== 2. CD-k 梯度逼近真 ML 梯度 ===")
print(f"真实 ML 梯度 = {grad_true:.6f}")
cd_vals = []
for k in [0, 1, 5, 20, 100]:
    g = cd_k_grad(theta, k)
    cd_vals.append(g)
    print(f"CD-k (k={k:3d}) 梯度 = {g:.6f}, 误差 = {abs(g-grad_true):.6f}")

# ---- 3. 无负相导致能量塌缩 ----
# 若只做正相（降低数据能量），E 可无限下降而无归一化约束 → 模型分布退化
# 用 theta 表示"能量曲率"：只降数据能量相当于 theta 持续增大 → 模型方差 1/theta→0
theta_seq = [theta]
for _ in range(200):
    theta_seq.append(theta_seq[-1] + 0.05 * 0.5)  # 只推低能量，无负相拉回
print("\n=== 3. 无负相 → 能量塌缩 ===")
print(f"theta 从 {theta_seq[0]:.2f} 单调增到 {theta_seq[-1]:.2f}，模型方差 1/theta: "
      f"{1/theta_seq[0]:.4f} → {1/theta_seq[-1]:.4f} → 0（分布退化）")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
ax.hist(flat, bins=50, density=True, alpha=0.7, color='tab:blue', label='Langevin 样本')
xx = np.linspace(-2, 4, 300)
ax.plot(xx, np.exp(-0.5 * (xx - mu0) ** 2 / sigma0 ** 2) / (np.sqrt(2 * np.pi) * sigma0), 'r-', lw=2, label='目标 N(1,0.64)')
ax.set_title('(a) Langevin 采样收敛'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
ks = [0, 1, 5, 20, 100]
ax.plot(ks, cd_vals, 'o-', color='tab:blue', label='CD-k 梯度')
ax.axhline(grad_true, color='r', ls='--', label='真实 ML 梯度')
ax.set_xlabel('k (Langevin 步数)'); ax.set_title('(b) CD-k 梯度逼近真梯度'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(theta_seq, [1 / t for t in theta_seq], color='tab:red')
ax.set_xlabel('theta（只降数据能量）'); ax.set_ylabel('模型方差 1/theta')
ax.set_title('(c) 无负相 → 方差塌缩到 0'); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_04_12_ebm_contrastive_divergence.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
