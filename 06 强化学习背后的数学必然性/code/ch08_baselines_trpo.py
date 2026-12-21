"""验证 OpenAI Baselines 中 TRPO 的数学核心：KL 信赖域与费雪信息度量。

TRPO (Schulman 等 ICML 2015) 在策略分布的流形上做约束优化：
    max_θ  E[ (π_θ/π_old) Â ]   s.t.  E[ KL(π_old ‖ π_θ) ] ≤ δ
欧氏参数步长会破坏概率分布（同样的 ‖Δθ‖ 在不同参数化下含义不同），
正确做法是用费雪信息矩阵 F 作为黎曼度量，自然梯度步 Δθ ∝ F^{-1}∇J，
步长由 KL 约束解析定出：Δθ = √(2δ / (gᵀF^{-1}g)) · F^{-1}g。

纯 NumPy 验证（高斯策略，KL 与费雪有闭式）：
1. 高斯策略 π_θ=N(μ_θ,σ²) 下，F=(1/σ²)I，KL(θ‖θ+Δ)=(1/2σ²)‖Δ‖²；
2. 自然梯度 F^{-1}g 与欧氏梯度 g 方向不同（各维尺度被费雪校正）；
3. TRPO 步长精确满足 KL=δ，且目标提升；欧氏定步长不满足 KL 约束。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(6)

D = 3
sigma = 1.0
# 策略均值 μ_θ(x)=θ·φ(x)，特征各维尺度不同 → 费雪 F=E[φφᵀ]/σ² 非各向同性
Phi = np.array([[1.0, 0.2, 0.1], [0.3, 2.0, 0.4], [0.1, 0.5, 0.3]])
F = Phi.T @ Phi / len(Phi) / sigma ** 2

# 目标：二次型 J(θ) = -0.5 (θ-θ*)ᵀ A (θ-θ*)，g=∇J=-A(θ-θ*)
theta_star = np.array([2.0, -1.0, 0.5])
A = np.diag([1.0, 4.0, 0.25])     # 各维曲率不同 → 自然梯度 ≠ 欧氏梯度
def grad(theta):
    return -A @ (theta - theta_star)
def J(theta):
    return -0.5 * (theta - theta_star) @ A @ (theta - theta_star)

theta_old = np.zeros(D)
g = grad(theta_old)

# ---- 1. KL 闭式验证 ----
def kl_gaussian(theta, delta):
    return 0.5 * delta @ F @ delta     # KL(θ‖θ+Δ)=0.5 ΔᵀFΔ（高斯策略闭式）

delta_test = np.array([0.1, 0.2, -0.05])
kl_formula = kl_gaussian(theta_old, delta_test)
# 直接按定义：KL=0.5 E[(Δᵀφ)²]/σ²
kl_numeric = 0.5 * np.mean((Phi @ delta_test) ** 2) / sigma ** 2
print("=== 高斯策略 KL 闭式 ===")
print(f"KL(θ‖θ+Δ)=0.5ΔᵀFΔ = {kl_formula:.6f}, 按 E[(Δᵀφ)²] 定义 = {kl_numeric:.6f} (应相等)")

# ---- 2. 自然梯度 vs 欧氏梯度方向 ----
g_euclid = g / np.linalg.norm(g)
g_natural = np.linalg.solve(F, g)
g_natural_dir = g_natural / np.linalg.norm(g_natural)
cos = g_euclid @ g_natural_dir
print(f"\n=== 梯度方向 ===")
print(f"欧氏梯度 g = {np.round(g, 3)}")
print(f"自然梯度 F⁻¹g = {np.round(g_natural, 3)}")
print(f"二者夹角余弦 = {cos:.4f}  (<1 说明曲率校正改变了方向)")

# ---- 3. TRPO 步长 vs 欧氏定步长 ----
delta_kl = 0.01   # KL 约束
# TRPO：Δ = sqrt(2δ / (gᵀF⁻¹g)) F⁻¹g
Finvg = np.linalg.solve(F, g)
step_trpo = np.sqrt(2 * delta_kl / (g @ Finvg)) * Finvg
kl_trpo = kl_gaussian(theta_old, step_trpo)
J_trpo = J(theta_old + step_trpo)

# 欧氏定步长：Δ = η g，取与 TRPO 同样欧氏范数（但忽略 KL 几何）
eta = np.linalg.norm(step_trpo) / np.linalg.norm(g)
step_euclid = eta * g
kl_euclid = kl_gaussian(theta_old, step_euclid)
J_euclid = J(theta_old + step_euclid)

print(f"\n=== 步长对比 (KL 约束 δ={delta_kl}) ===")
print(f"TRPO 步: KL={kl_trpo:.6f} (应=δ), ΔJ={J_trpo-J(theta_old):.4f}")
print(f"欧氏步: KL={kl_euclid:.6f} (相对 δ 偏离 {abs(kl_euclid-delta_kl)/delta_kl:.1%}), ΔJ={J_euclid-J(theta_old):.4f}")

# KL 随步长缩放的二次增长
scales = np.linspace(0.2, 1.5, 20)
kl_scaled = [kl_gaussian(theta_old, s * step_trpo) for s in scales]
print(f"KL 随步长缩放呈二次增长: KL(1.0×)={kl_gaussian(theta_old,step_trpo):.4f}, KL(1.5×)={kl_gaussian(theta_old,1.5*step_trpo):.4f}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.bar(np.arange(D), np.abs(g_euclid), alpha=0.7, label='欧氏梯度(归一化)')
ax.bar(np.arange(D), np.abs(g_natural_dir), alpha=0.7, label='自然梯度(归一化)')
ax.set_title('费雪度量校正梯度方向'); ax.set_xlabel('维度'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(scales, kl_scaled, 'b-', lw=2)
ax.axhline(delta_kl, color='r', ls='--', label=f'KL 约束 δ={delta_kl}')
ax.axvline(1.0, color='g', ls=':', label='TRPO 步恰好触界')
ax.set_title('KL 随步长二次增长'); ax.set_xlabel('步长缩放'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[2]
ax.bar(['TRPO', '欧氏步'], [J_trpo - J(theta_old), J_euclid - J(theta_old)], color=['tab:green', 'tab:orange'])
ax.set_title('目标提升 ΔJ'); ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_06_08_baselines_trpo.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
