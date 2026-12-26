"""5.3.14 Organizational AGI: 自演进组织的成本–收益准入与成员替换鲁棒性（教学验算）。
来源 arXiv:2612.31967
核对：结构变更的净收益判据、通信成本超线性增长下的临界规模、
以及共享记忆/规则对成员替换后性能衰减的抑制。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np

rng = np.random.default_rng(20261226)

# ---------- (a) 成本–收益准入判据 ----------
def net_gain(delta_quality, n_agents, delta_edges, c_review=0.6):
    c_comm = 0.045 * delta_edges * np.sqrt(n_agents) + 0.008 * n_agents ** 1.4
    return delta_quality - c_comm - c_review, c_comm

g1, c1 = net_gain(1.5, 8, 4)
g2, c2 = net_gain(0.4, 8, 4)
assert g1 > 0 and g2 < 0, '判据应接受高收益变更、拒绝低收益变更'

# ---------- (b) 通信开销随规模超线性增长 → 临界规模 ----------
sizes = np.arange(4, 41, 2)
gain_curve = np.array([net_gain(1.5, int(n), int(n))[0] for n in sizes])
cost_curve = np.array([net_gain(1.5, int(n), int(n))[1] for n in sizes])
crit_idx = int(np.argmax(gain_curve < 0))
n_crit = int(sizes[crit_idx])
assert gain_curve[0] > 0 and n_crit < sizes[-1], '应存在净收益转负的临界规模'

# ---------- (c) 成员替换下的性能衰减：固定流水线 vs 自适应组织 ----------
R, K = 60, 8  # 60 轮任务，7 次成员替换
def run_org(adaptive):
    q = 0.78
    hist = []
    for r in range(R):
        if r % 8 == 0 and r > 0:
            loss = 0.025 if adaptive else 0.11
            q = max(0.2, q - loss)
        q = min(0.96, q + (0.014 if adaptive else 0.009))
        hist.append(q)
    return np.array(hist)

q_fixed = run_org(False)
q_adapt = run_org(True)
assert np.mean(q_adapt[40:]) > np.mean(q_fixed[40:]), '自适应组织替换后应保持更高性能'
assert np.min(q_adapt) > np.min(q_fixed) * 1.15

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].plot(sizes, gain_curve, 'o-', color='#1b9e77', lw=1.8, label='结构变更净收益')
ax[0].plot(sizes, cost_curve, 's-', color='#d95f02', lw=1.8, label='通信 + 审查成本')
ax[0].axhline(0, color='k', lw=0.8)
ax[0].axvline(n_crit, color='#7570b3', linestyle='--', label=f'临界规模 n≈{n_crit}')
ax[0].set_title('成本–收益自演进准入与临界规模')
ax[0].set_xlabel('代理数 $n$')
ax[0].set_ylabel('收益 / 成本')
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].plot(np.arange(1, R + 1), q_fixed, color='#d95f02', lw=1.6, label='固定角色流水线')
ax[1].plot(np.arange(1, R + 1), q_adapt, color='#1b9e77', lw=1.6, label='自适应组织（共享记忆/规则）')
for r in range(8, R, 8):
    ax[1].axvline(r+1, color='#999999', linestyle=':', lw=0.9)
ax[1].set_title('成员替换（虚线）下的性能衰减与恢复')
ax[1].set_xlabel('运行轮次')
ax[1].set_ylabel('任务质量')
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_08_10_org_agi_cost_benefit.png', dpi=150)
print(f'[OK] 准入判据: 高收益净增益={g1:.3f}（接受）, 低收益={g2:.3f}（拒绝）')
print(f'[OK] 通信成本临界规模 n≈{n_crit}')
print(f'[OK] 替换后均值 固定={np.mean(q_fixed[40:]):.4f} vs 自适应={np.mean(q_adapt[40:]):.4f}')
