import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)
target_action = 4.5
def unknown_blackbox_env(action):
    return - (action - target_action)**2 + np.random.normal(0, 0.5)

theta_mu = 0.0
theta_sigma = 1.5

lr_mu = 0.08
epochs = 150
mu_history = []

for ep in range(epochs):
    sampled_actions = np.random.normal(theta_mu, theta_sigma, size=30)
    rewards = np.array([unknown_blackbox_env(a) for a in sampled_actions])
    
    log_prob_grads = (sampled_actions - theta_mu) / (theta_sigma**2)
    
    policy_gradient = np.mean(log_prob_grads * rewards)
    
    theta_mu += lr_mu * policy_gradient
    mu_history.append(theta_mu)

plt.figure(figsize=(9.5, 5))
plt.plot(range(1, epochs+1), mu_history, 'm-o', lw=2.5, markersize=4, label='参数化连续高斯策略均值 μ_θ 进化路径')
plt.axhline(target_action, color='blue', ls='--', lw=2.8, label=f'环境黑盒未知最强真实靶心 a* = {target_action}')

plt.title('似然比 REINFORCE 连续策略梯度搜索：彻底绕开黑盒环境转移导数对齐', fontsize=13)
plt.xlabel('策略优化迭代回合 Epochs', fontsize=11)
plt.ylabel('连续策略期望输出均值 μ_θ', fontsize=11)
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_06_05_01.png', dpi=150)
plt.show()

print(f"目标动作: {target_action}")
print(f"最终策略均值: {mu_history[-1]:.4f}")
print(f"策略梯度搜索成功逼近目标，误差仅为 {abs(mu_history[-1] - target_action):.4f}")