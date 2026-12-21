import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
num_states = 20
num_actions = 3
gamma = 0.9

P_trans = np.random.uniform(0.1, 1.0, (num_states, num_actions, num_states))
P_trans /= np.sum(P_trans, axis=2, keepdims=True)
R_mat = np.random.normal(1.0, 3.0, (num_states, num_actions))

policy = np.random.uniform(0.1, 1.0, (num_states, num_actions))
policy /= np.sum(policy, axis=1, keepdims=True)

R_pi = np.sum(policy * np.sum(P_trans * R_mat[:, :, np.newaxis], axis=2), axis=1)
P_pi = np.zeros((num_states, num_states))
for s in range(num_states):
    for s_prime in range(num_states):
        P_pi[s, s_prime] = np.sum(policy[s] * P_trans[s, :, s_prime])

V_pi_exact = np.linalg.inv(np.eye(num_states) - gamma * P_pi) @ R_pi

V_iter = np.zeros(num_states)
errors = []
for k in range(100):
    V_new = R_pi + gamma * (P_pi @ V_iter)
    errors.append(np.max(np.abs(V_new - V_iter)))
    V_iter = V_new

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].semilogy(range(100), errors, 'b-', lw=2.5)
axes[0].set_title('贝尔曼期望方程迭代收敛验证', fontsize=13)
axes[0].set_xlabel('迭代步数 k', fontsize=11)
axes[0].set_ylabel('最大误差 ||V_k - V_{k-1}||_∞', fontsize=11)
axes[0].grid(True, alpha=0.3)

axes[1].plot(V_pi_exact, V_iter, 'ro', markersize=5)
axes[1].plot(V_pi_exact, V_pi_exact, 'k--', lw=2.5)
axes[1].set_title('解析解与迭代解一致性对比', fontsize=13)
axes[1].set_xlabel('矩阵逆解析解 V^π', fontsize=11)
axes[1].set_ylabel('迭代收敛解 V_iter', fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_06_01_01.png', dpi=150)
plt.show()

print(f"解析解与迭代解的最大误差: {np.max(np.abs(V_pi_exact - V_iter)):.6f}")
print(f"矩阵逆解验证: (I - γP^π)V^π = R^π 成立")
print(f"验证误差: {np.max(np.abs((np.eye(num_states) - gamma * P_pi) @ V_pi_exact - R_pi)):.6f}")