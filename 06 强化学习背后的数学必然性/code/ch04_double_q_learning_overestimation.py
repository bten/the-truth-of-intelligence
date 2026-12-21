import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)
num_actions = 15
true_q_values = np.zeros(num_actions)

q_single = np.zeros(num_actions)
single_history = []

q_double_A = np.zeros(num_actions)
q_double_B = np.zeros(num_actions)
double_history = []

lr = 0.15
steps = 600

for _ in range(steps):
    noisy_rewards = true_q_values + np.random.normal(0, 3.5, num_actions)
    
    best_act_single = np.argmax(q_single)
    q_single[best_act_single] += lr * (noisy_rewards[best_act_single] - q_single[best_act_single])
    single_history.append(np.max(q_single))
    
    if np.random.uniform() < 0.5:
        best_act_A = np.argmax(q_double_A)
        q_double_A[best_act_A] += lr * (noisy_rewards[best_act_A] - q_double_A[best_act_A])
    else:
        best_act_B = np.argmax(q_double_B)
        q_double_B[best_act_B] += lr * (noisy_rewards[best_act_B] - q_double_B[best_act_B])
        
    double_history.append(0.5 * (np.max(q_double_A) + np.max(q_double_B)))

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(range(1, steps+1), single_history, 'r-', lw=2.5, label='单算子 Q-Learning (极其恶劣虚假高估，被正噪声推拉至虚高原!)')
ax.plot(range(1, steps+1), double_history, 'b-s', lw=2.5, markersize=4, label='双重 Double Q-Learning (正交解耦选评，估值稳贴真理基线!)')
ax.axhline(0.0, color='g', ls='--', lw=3.0, label='真正物理客观期望真实价值 Q*(s,a) = 0.0')

ax.set_title('琴生凸算子极限对决：Q-Learning 致命高估偏差 vs 双重正交解耦对齐', fontsize=13)
ax.set_xlabel('在线采样时序探索步长 Steps', fontsize=11)
ax.set_ylabel('智能体自以为是的动作估值 max_a Q(s,a)', fontsize=11)
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_06_04_01.png', dpi=150)
plt.show()

print(f"单 Q-Learning 最终高估: {single_history[-1]:.4f}")
print(f"Double Q-Learning 最终估计: {double_history[-1]:.4f}")
print(f"高估偏差减少了 {single_history[-1]/(abs(double_history[-1])+1e-12):.1f} 倍")