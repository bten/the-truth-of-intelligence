import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

actions = np.linspace(-4, 4, 300)
q_vals = 8.0 * np.exp(-0.5 * ((actions - (-2.0)) / 0.5)**2) + 11.0 * np.exp(-0.5 * ((actions - 2.2) / 0.8)**2)

greedy_policy = np.zeros_like(actions)
greedy_policy[np.argmax(q_vals)] = 1.0

alpha_temp = 1.2
exp_q = np.exp(q_vals / alpha_temp)
soft_policy = exp_q / np.sum(exp_q)

alpha_hot = 4.0
exp_q_hot = np.exp(q_vals / alpha_hot)
hot_policy = exp_q_hot / np.sum(exp_q_hot)

fig, ax1 = plt.subplots(figsize=(10, 5.5))

color_q = 'black'
ax1.plot(actions, q_vals, color=color_q, lw=3.0, label='客观环境动作期望价值 Q*(s, a)')
ax1.set_xlabel('可选连续动作坐标参数 a', fontsize=11)
ax1.set_ylabel('客观回报数值期望', color=color_q, fontsize=11)
ax1.tick_params(axis='y', labelcolor=color_q)
ax1.grid(True, alpha=0.2)

ax2 = ax1.twinx()
ax2.plot(actions, soft_policy, 'b-', lw=3.0, label=f'SAC 适度温热玻尔兹曼策略 (α={alpha_temp}, 优异多向多峰兼顾!)')
ax2.plot(actions, hot_policy, 'g--', lw=2.2, label=f'超高温泛漫探索策略 (α={alpha_hot}, 自发填满所有次优空间)')
ax2.stem([actions[np.argmax(q_vals)]], [0.035], linefmt='r-', markerfmt='ro', basefmt=' ', label='冷冻极值贪心策略 (α→0, 死缩单一死点)')

ax2.set_ylabel('智能体生成的策略动作概率分布 π(a|s)', color='blue', fontsize=11)
ax2.tick_params(axis='y', labelcolor='blue')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

plt.title('统计物理自由能对偶实操：熵温度如何撬开非平衡多峰动作探索', fontsize=13)
plt.tight_layout()
plt.savefig('fig_06_08_01.png', dpi=150)
plt.show()

print(f"贪心策略熵: {-(greedy_policy * np.log(greedy_policy + 1e-12)).sum():.4f} (接近0)")
print(f"适度温度策略熵: {-(soft_policy * np.log(soft_policy + 1e-12)).sum():.4f}")
print(f"高温探索策略熵: {-(hot_policy * np.log(hot_policy + 1e-12)).sum():.4f}")
print("SAC通过熵正则化实现了探索与利用的热力学平衡")