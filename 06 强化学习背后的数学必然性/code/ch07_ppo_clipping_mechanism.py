import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
A_hat = 10.0
clip_eps = 0.2

theta_shifts = np.linspace(-0.5, 0.8, 400)

r_ratios = np.exp(theta_shifts)
loss_unconstrained = r_ratios * A_hat

clipped_ratios = np.clip(r_ratios, 1.0 - clip_eps, 1.0 + clip_eps)
loss_ppo_clipped = np.minimum(loss_unconstrained, clipped_ratios * A_hat)

fig, ax = plt.subplots(figsize=(9.5, 5.5))

ax.plot(r_ratios, loss_unconstrained, 'r--', lw=2.5, label='普通无约束重要性采样优化目标 (随步幅放大无限狂飙)')
ax.plot(r_ratios, loss_ppo_clipped, 'b-', lw=3.5, label=f'PPO Clip 截断目标 (当 r_t > 1+ε={1+clip_eps} 导数瞬间归零截流!)')

ax.axvline(1.0 - clip_eps, color='g', ls=':', lw=2.5, label='底下边界护栏 1-ε=0.8')
ax.axvline(1.0 + clip_eps, color='g', ls=':', lw=2.5, label='高位安全界限 1+ε=1.2')

ax.fill_between([1.0+clip_eps, max(r_ratios)], 0, max(loss_unconstrained), color='gray', alpha=0.15, label='导数被砍断零更新的安全停止区')

ax.set_title('黎曼信任区域对偶代数平替：PPO Clipping 一阶截断如何守护策略安全', fontsize=12)
ax.set_xlabel('重要性比率参数 r_t(θ) = π_θ / π_old', fontsize=11)
ax.set_ylabel('代理损失激励函数数值 Surrogate Objective', fontsize=11)
ax.set_xlim(0.5, 2.2); ax.set_ylim(0, 22)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_06_07_01.png', dpi=150)
plt.show()

print(f"无约束目标在 r_t=2.0 时: {loss_unconstrained[r_ratios.argmax()]:.2f}")
print(f"PPO截断目标在 r_t=2.0 时: {loss_ppo_clipped[r_ratios.argmax()]:.2f}")
print(f"PPO成功将无约束增长截断在 {1+clip_eps} 倍边界内")