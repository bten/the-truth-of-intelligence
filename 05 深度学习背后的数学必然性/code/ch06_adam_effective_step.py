"""验证 Adam 优化器的"有效步长上界"定理。

来自 labmlai/annotated_deep_learning_paper_implementations 的 adam.py 旁注：
当取 epsilon=0 时，Adam 的单步有效更新
    Δt = α · m̂_t / (√v̂_t)
满足上界
    |Δt| ≤ α · (1-β1)/√(1-β2)   当 1-β1 > √(1-β2)
    |Δt| ≤ α                      否则
这是一个与梯度历史 g_1..g_t 完全无关的、由 (β1,β2) 决定的常数上界——
本质是加权平均的柯西-施瓦茨不等式：|E_w[g]| ≤ √(E_w[g²])。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(0)
T = 200
alpha = 1e-3
beta1, beta2 = 0.9, 0.999


def adam_effective_steps(grad_seq, b1=beta1, b2=beta2):
    """逐时刻计算 Adam 偏差修正后的有效步长 Δt = α·m̂_t/(√v̂_t+ε)，ε=0。"""
    m = v = 0.0
    steps = []
    for t, g in enumerate(grad_seq, start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        steps.append(alpha * m_hat / (np.sqrt(v_hat) + 1e-300))
    return np.array(steps)


# 场景一：常值梯度 g=1。此时 m̂=v̂=1，有效步长应恒等于 α。
const_steps = adam_effective_steps(np.ones(T))

# 场景二：随机梯度（高斯）。有效步长的经验分布应被理论上界包住。
rand_grads = np.random.randn(T)
rand_steps = adam_effective_steps(rand_grads)

# 场景三：稀疏梯度——绝大多数时刻为 0，偶发脉冲。检验脉冲时刻是否越界。
sparse_grads = (np.random.rand(T) < 0.05) * np.random.randn(T) * 8
sparse_steps = adam_effective_steps(sparse_grads)

# 理论上界
if 1 - beta1 > np.sqrt(1 - beta2):
    bound = alpha * (1 - beta1) / np.sqrt(1 - beta2)
else:
    bound = alpha
print(f"β1={beta1}, β2={beta2}: 理论上界 = {bound:.6e} (α={alpha})")
print(f"常值梯度有效步长: min={const_steps.min():.6e} max={const_steps.max():.6e}")
print(f"随机梯度 |Δt| 最大: {np.abs(rand_steps).max():.6e}")
print(f"稀疏梯度 |Δt| 最大: {np.abs(sparse_steps).max():.6e}")
print(f"是否全部不越界: {max(np.abs(rand_steps).max(), np.abs(sparse_steps).max()) <= bound * 1.001}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

axes[0].plot(const_steps / alpha, 'b-', lw=2)
axes[0].axhline(1.0, color='r', ls='--', label='理论值 Δt=α')
axes[0].set_title('常值梯度 g=1：有效步长恒为 α')
axes[0].set_xlabel('迭代步 t'); axes[0].set_ylabel('Δt / α')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(np.abs(rand_steps) / alpha, 'g-', lw=1.2, label='|Δt|/α')
axes[1].axhline(bound / alpha, color='r', ls='--', label=f'上界 {bound/alpha:.3f}α')
axes[1].set_title('高斯随机梯度：始终被上界包住')
axes[1].set_xlabel('迭代步 t'); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(np.abs(sparse_steps) / alpha, 'purple', lw=1.2, label='|Δt|/α')
axes[2].axhline(bound / alpha, color='r', ls='--', label=f'上界 {bound/alpha:.3f}α')
axes[2].set_title('稀疏脉冲梯度：单步冲击也不越界')
axes[2].set_xlabel('迭代步 t'); axes[2].legend(); axes[2].grid(alpha=0.3)

fig.suptitle('Adam 有效步长的柯西-施瓦茨上界：与梯度历史无关的常数护栏', fontsize=13)
plt.tight_layout()
plt.savefig('fig_05_06_adam_effective_step.png', dpi=150)
plt.show()
