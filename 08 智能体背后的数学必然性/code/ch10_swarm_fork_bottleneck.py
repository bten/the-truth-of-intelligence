"""5.3.13 Decentralized Agent Swarms: 并行活动、版本分叉与组织结构（教学验算）。
来源 arXiv:2612.31265
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
T = 30

def simulate(n_agents, org='shared', comm=0.5, base_skill=0.5):
    """org: shared(共享工作区+合并) / pr(仅 PR 通信)；返回活动量、累积进展、分叉率、互验率。"""
    main = 0                                  # 胜出主线版本
    versions = [0]                            # 所有出现的版本
    cumulative = 0                            # 在胜出版本上继续构建的次数
    activity = 0
    cross_checks = 0
    for t in range(T):
        for a in range(n_agents):
            activity += 1
            # 是否读到最新主线：共享工作区更可靠，PR 通信更滞后
            see = (0.92 if org == 'shared' else 0.45) + 0.12 * comm
            if rng.random() < min(see, 0.99):
                parent = main
                cross_checks += 1
                if rng.random() < 0.75:       # 在胜出主线上推进
                    main += 1; cumulative += 1
                else:
                    v = max(versions) + 1; versions.append(v)
            else:
                v = max(versions) + 1; versions.append(v)   # 分叉
    fork_rate = 1 - (cumulative + 1) / max(activity, 1)
    verify_rate = cross_checks / max(activity, 1)
    return activity, cumulative, fork_rate, verify_rate

# ---------- (a) 并行度上升，活动线性增但累积进展边际递减 ----------
ns = np.array([1, 2, 4, 6, 8])
act_n, prog_n, fork_n, ver_n = [], [], [], []
for n in ns:
    a, c, f, v = simulate(n, 'shared', 0.5)
    act_n.append(a); prog_n.append(c); fork_n.append(f); ver_n.append(v)
act_n = np.array(act_n); prog_n = np.array(prog_n); fork_n = np.array(fork_n)
eff = prog_n / act_n
assert act_n[-1] / act_n[0] == 8.0
assert eff[-1] < eff[0] and prog_n[-1] < 8 * prog_n[0]

# ---------- (b) 组织结构比通信丰富度更关键 ----------
org_shared = np.mean([simulate(8, 'shared', c)[1] for c in np.linspace(0, 1, 12) for _ in range(3)])
org_pr = np.mean([simulate(8, 'pr', c)[1] for c in np.linspace(0, 1, 12) for _ in range(3)])
comm_gain_shared = np.mean([simulate(8, 'shared', 1.0)[1] for _ in range(10)]) - \
                   np.mean([simulate(8, 'shared', 0.0)[1] for _ in range(10)])
assert org_shared > org_pr + 15
assert abs(comm_gain_shared) < (org_shared - org_pr)

# ---------- (c) 强基座留给同伴的改进空间小 ----------
skill = np.linspace(0.3, 0.95, 8)
gain_swarm = []
for s in skill:
    solo = int(T * s)
    _, prog, _, _ = simulate(8, 'shared', 0.5)
    gain_swarm.append(max(prog - solo, 0))
gain_swarm = np.array(gain_swarm)
assert gain_swarm[0] > gain_swarm[-1]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
axes[0].plot(ns, act_n / 100, 'o-', color='#999999', label='activity')
axes[0].plot(ns, prog_n / 100, 's-', color='#166075', label='cumulative progress')
axes[0].set(xlabel='Parallel agents n', ylabel='Count (x100)', title='(a) Activity vs progress')
axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].bar(['shared workspace', 'PR-only'], [org_shared, org_pr], color=['#166075', '#db753a'])
axes[1].set(ylabel='Cumulative progress', title='(b) Organization > communication')
axes[1].grid(alpha=.3, axis='y')
axes[2].plot(skill, gain_swarm, 'o-', color='#db753a')
axes[2].set(xlabel='Single-agent competence', ylabel='Swarm gain over solo', title='(c) Diminishing headroom')
axes[2].grid(alpha=.3)

fig.savefig(Path(__file__).with_name('fig_08_10_swarm_fork_bottleneck.png'), dpi=150)
print('[OK] n=8 activity/progress:', act_n[-1], prog_n[-1], 'efficiency:', round(eff[0], 2), '->', round(eff[-1], 2))
print('[OK] org shared vs PR:', round(org_shared, 1), 'vs', round(org_pr, 1))
print('[OK] swarm gain skill 0.3->0.95:', gain_swarm[0], '->', gain_swarm[-1])
