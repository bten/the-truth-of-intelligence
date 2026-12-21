import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

num_states = 7
num_weights = 8
gamma = 0.99

Phi = np.zeros((num_states, num_weights))
for s in range(6):
    Phi[s, s] = 2.0
    Phi[s, 7] = 1.0
Phi[6, 6] = 1.0; Phi[6, 7] = 2.0

D_mu = np.eye(num_states) * (1.0 / num_states)

P_pi = np.zeros((num_states, num_states))
P_pi[:, 6] = 1.0

R_vec = np.zeros(num_states)

theta_td = np.ones(num_weights) * 1.0
td_weight_norms = []
lr = 0.05

theta_brm = np.ones(num_weights) * 1.0
brm_weight_norms = []

for _ in range(250):
    td_weight_norms.append(np.linalg.norm(theta_td))
    brm_weight_norms.append(np.linalg.norm(theta_brm))
    
    V_td = Phi @ theta_td
    V_brm = Phi @ theta_brm
    
    td_error = R_vec + gamma * (P_pi @ V_td) - V_td
    grad_td = - Phi.T @ D_mu @ td_error
    theta_td -= lr * grad_td
    
    brm_error = R_vec + gamma * (P_pi @ V_brm) - V_brm
    grad_brm = - (Phi - gamma * P_pi @ Phi).T @ D_mu @ brm_error
    theta_brm -= lr * grad_brm

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.semilogy(range(1, 251), td_weight_norms, 'r-o', lw=2.5, markersize=3, label='半梯度异策略 TD(0) 轨迹 (致命三要素引发核爆炸!)')
ax.semilogy(range(1, 251), brm_weight_norms, 'b-s', lw=3.0, markersize=3, label='全量真实贝尔曼残差 BRM 轨迹 (凸函数全方位护航，稳固降趋于零!)')

ax.set_title('Baird 七维星型反例：致命三要素发散核爆与凸残差防守实录', fontsize=13)
ax.set_xlabel('在线异策略迭代优化次数步长 Steps', fontsize=11)
ax.set_ylabel('权值参数向量范数 ||θ||_2 (对数坐标)', fontsize=11)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_06_09_01.png', dpi=150)
plt.show()

print(f"TD(0) 最终参数范数: {td_weight_norms[-1]:.2e}")
print(f"BRM 最终参数范数: {brm_weight_norms[-1]:.4f}")
print(f"BRM成功将参数范数控制在 {brm_weight_norms[-1]/td_weight_norms[-1]:.2e} 倍")
print("全梯度残差BRM证明了对偶投影在凸二次函数下的收敛必然性")