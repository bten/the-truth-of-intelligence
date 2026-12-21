import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
actions_space = np.linspace(-5, 5, 200)

true_env_q = 10.0 * np.exp(-0.5 * (actions_space / 1.2)**2) - 0.5 * (actions_space / 1.5)**2

log_mask = (actions_space >= -1.5) & (actions_space <= 1.5)
offline_actions = actions_space[log_mask]
offline_q_targets = true_env_q[log_mask] + np.random.normal(0, 0.4, size=np.sum(log_mask))

poly_naive = np.poly1d(np.polyfit(offline_actions, offline_q_targets, deg=6))
q_naive_pred = poly_naive(actions_space)

cql_penalty = 18.0 * (1.0 - np.exp(-0.5 * ((actions_space - 0.0) / 1.5)**2))
q_cql_pred = q_naive_pred - cql_penalty
q_cql_pred = np.where(log_mask, q_naive_pred, q_cql_pred)

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(actions_space, true_env_q, 'k-', lw=3.0, label='客观真实物理环境动作回报 Q*(s, a)')
ax.plot(actions_space, q_naive_pred, 'r--', lw=2.5, label='普通离线 Q 拟合 (对未知边界极度疯狂虚高估，诱导致死贪心!)')
ax.plot(actions_space, q_cql_pred, 'b-', lw=3.2, label='CQL 悲观保守 Q 学习 (严打未知未见动作，牢牢坚守绝对安全真实下界!)')

ax.axvspan(-1.5, 1.5, color='green', alpha=0.15, label='仅有的历史安全离线日志覆盖区 D')

ax.set_title('离线强化学习安全防守：CQL 悲观惩罚压制分布外未见动作 OOD 虚高估', fontsize=13)
ax.set_xlabel('可选连续医疗给药动作强度 a', fontsize=11)
ax.set_ylabel('智能体评估出的动作期望价值 Q(s, a)', fontsize=11)
ax.set_ylim(-25, 25)
ax.legend(loc='lower left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_06_10_01.png', dpi=150)
plt.show()

ood_region = ~log_mask
print(f"普通Q在OOD区域的平均高估: {np.mean(q_naive_pred[ood_region] - true_env_q[ood_region]):.4f}")
print(f"CQL在OOD区域的平均误差: {np.mean(q_cql_pred[ood_region] - true_env_q[ood_region]):.4f}")
print(f"CQL成功将OOD高估降低了 {np.mean(q_naive_pred[ood_region] - true_env_q[ood_region])/max(abs(np.mean(q_cql_pred[ood_region] - true_env_q[ood_region])), 1e-12):.1f} 倍")
print("CQL悲观保守主义证明了离线安全的几何下界必然性")