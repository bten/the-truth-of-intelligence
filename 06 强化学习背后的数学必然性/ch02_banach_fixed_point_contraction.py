import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
num_states = 30
num_actions = 4
gamma = 0.88

P_trans = np.random.uniform(0.1, 1.0, (num_states, num_actions, num_states))
P_trans /= np.sum(P_trans, axis=2, keepdims=True)
R_mat = np.random.normal(2.0, 5.0, (num_states, num_actions))

def bellman_optimality_operator(V):
    Q = R_mat + gamma * np.einsum('san,n->sa', P_trans, V)
    return np.max(Q, axis=1)

V_star = np.zeros(num_states)
for _ in range(500):
    V_star = bellman_optimality_operator(V_star)

V_guess1 = np.full(num_states, 200.0)
V_guess2 = np.full(num_states, -150.0)
V_guess3 = np.random.normal(0, 300.0, num_states)

dist_star1, dist_star2, dist_12 = [], [], []

for k in range(25):
    dist_star1.append(np.max(np.abs(V_guess1 - V_star)))
    dist_star2.append(np.max(np.abs(V_guess2 - V_star)))
    dist_12.append(np.max(np.abs(V_guess1 - V_guess2)))

    V_guess1 = bellman_optimality_operator(V_guess1)
    V_guess2 = bellman_optimality_operator(V_guess2)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

steps_x = np.arange(25)
axes[0].semilogy(steps_x, dist_star1, 'r-o', lw=2.5, label='初始极大高估猜测 $V_1$ 到最优解距离')
axes[0].semilogy(steps_x, dist_star2, 'b-s', lw=2.5, label='初始极度负值低估 $V_2$ 到最优解距离')

theoretical_line = dist_star1[0] * (gamma ** steps_x)
axes[0].semilogy(steps_x, theoretical_line, 'k--', lw=2, label=f'理论压缩上界 $\\gamma^k$ (γ={gamma})')

axes[0].set_title('巴拿赫不动点收缩验证：无论起步疯狂，必然被黑洞吸缩至唯一解', fontsize=12)
axes[0].set_xlabel('贝尔曼最优算子迭代步数 k', fontsize=11)
axes[0].set_ylabel('无穷范数最大距离空间偏差 (对数坐标)', fontsize=11)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

ratios = np.array(dist_12[1:]) / (np.array(dist_12[:-1]) + 1e-12)
axes[1].plot(steps_x[1:], ratios, 'm-^', lw=2.5, markersize=7, label='实测两轨对距离收缩因子')
axes[1].axhline(gamma, color='g', ls='--', lw=2.5, label=f'理论巴拿赫压缩系数上限 γ = {gamma}')
axes[1].set_title('压缩算子核心性质验证：每次作用都强制空间距离缩短至少 γ 倍', fontsize=12)
axes[1].set_xlabel('迭代步长 k', fontsize=11)
axes[1].set_ylabel('收缩比率 Ratio', fontsize=11)
axes[1].set_ylim(0.0, 1.05)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_06_02_01.png', dpi=150)
plt.show()

print(f"最终收敛到唯一不动点 V*，验证 T*V* = V*")
print(f"验证误差: {np.max(np.abs(bellman_optimality_operator(V_star) - V_star)):.10f}")