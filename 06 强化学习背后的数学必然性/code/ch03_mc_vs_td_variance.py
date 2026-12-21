import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(666)
chain_length = 50
gamma = 0.95
true_reward_per_step = 1.0

true_v0 = sum([ (gamma**t) * true_reward_per_step for t in range(chain_length) ])

num_episodes = 80
mc_estimates = []
td_estimates = []

cur_mc_v0 = 0.0
cur_td_v = np.zeros(chain_length + 1)
alpha_lr = 0.12

mc_history = []
td_history = []

for ep in range(num_episodes):
    step_rewards = [ true_reward_per_step + np.random.normal(0, 2.0) for _ in range(chain_length) ]
    
    G_total = sum([ (gamma**t) * step_rewards[t] for t in range(chain_length) ])
    cur_mc_v0 += alpha_lr * (G_total - cur_mc_v0)
    mc_history.append(cur_mc_v0)
    
    for t in range(chain_length):
        delta_t = step_rewards[t] + gamma * cur_td_v[t+1] - cur_td_v[t]
        cur_td_v[t] += alpha_lr * delta_t
    td_history.append(cur_td_v[0])

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(range(1, num_episodes+1), mc_history, 'r-o', lw=1.8, markersize=4, alpha=0.8, 
        label='蒙特卡洛 MC(0) 估计量 (累积长链方差爆炸，震荡剧烈难以安定)')
ax.plot(range(1, num_episodes+1), td_history, 'b-s', lw=2.5, markersize=5, 
        label='时序差分 TD(0) 估计量 (单步自举斩断噪声链，方差极低稳固贴合!)')
ax.axhline(true_v0, color='g', ls='--', lw=2.8, label=f'真正客观真实期望起点价值 V*(S0) = {true_v0:.2f}')

ax.set_title('无模型时序估值实战对决：MC 高方差颠簸 vs TD 低方差自举极速收敛', fontsize=13)
ax.set_xlabel('经历的完整长链抽样回合数 Episodes', fontsize=11)
ax.set_ylabel('起点状态价值估计 V(S0)', fontsize=11)
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_06_03_01.png', dpi=150)
plt.show()

print(f"真实价值 V*(S0) = {true_v0:.4f}")
print(f"MC 最终估计: {mc_history[-1]:.4f}, 方差: {np.var(mc_history[-20:]):.4f}")
print(f"TD 最终估计: {td_history[-1]:.4f}, 方差: {np.var(td_history[-20:]):.4f}")
print(f"TD 方差相比 MC 降低了 {np.var(mc_history[-20:])/np.var(td_history[-20:]):.1f} 倍")