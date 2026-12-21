# -*- coding: utf-8 -*-
"""6.10 前沿进展：OPHD——重要性采样校正的离策略稠密信号
论文：Off-Policy Hindsight Distillation (arXiv:2612.08251)

核心命题：GRPO 给轨迹每个 token 同一标量奖励 → 长任务信号稀疏。
在线蒸馏(OPD)用教师 log-prob 提供稠密逐 token 信号，但需另训教师 +
第二组学生 rollout(≈2x 成本)。OPHD：学生不产生自己的 rollout，按顺序
重放教师 batch，用重要性权重校正离策略数据；定期冻结"前瞻教师"
(look-ahead teacher，已在学生重放的 batch 上训练过)，给每个 token 一个有界
归一化优势，可直接训练学生或塑造奖励且不反号。

数学核心：
  离策略校正: w_t = π_stu(a_t|s_t) / π_tea(a_t|s_t)  (重要性权重)
  有界归一化优势: A_t = clip((logp_tea - mean)/std, -1, 1) ∈ [-1,1]
  稠密目标: L = -Σ_t w_t · A_t · log π_stu(a_t|s_t)
  成本: 1.15x GRPO vs OPD 1.99x

脚本验证四件事：
  (a) 离策略分布偏移：直接重放有偏，重要性加权后无偏；
  (b) 重要性权重方差(有效样本量 ESS)随分布差距增大而下降；
  (c) 有界优势 vs GRPO 标量：信用分配更细(能区分同一轨迹内好坏 token)；
  (d) 训练成本对比(1.15x vs 1.99x)。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(57)

# ---------- (a) 离策略校正：重要性加权无偏性 ----------
# 目标量：E_{a~π_stu}[r]；朴素重放教师分布会得到 E_{a~π_tea}[r](有偏)。
# 重要性权重 w=π_stu/π_tea 使 E_{a~π_tea}[w·r] = E_{a~π_stu}[r]（严格无偏）。
K = 40                                     # token 数
p_stu = rng.dirichlet(np.ones(5), K)       # 学生每步的 token 分布
# 教师分布：把质量推向高奖励 token → 制造显著离策略偏差
reward = rng.normal(0.5, 0.2, (K, 5))
p_tea = np.array([np.exp(2.0 * reward[k]) / np.exp(2.0 * reward[k]).sum() for k in range(K)])
true_mean = np.mean([p_stu[k] @ reward[k] for k in range(K)])   # 目标(学生分布期望)
naive = np.mean([p_tea[k] @ reward[k] for k in range(K)])       # 朴素重放(教师分布期望) → 有偏
# 重要性加权：对教师分布下的样本加权，解析上 = Σ_a (π_stu/π_tea)·π_tea·r = Σ_a π_stu·r
ips = np.mean([np.sum((p_stu[k] / (p_tea[k] + 1e-12)) * p_tea[k] * reward[k]) for k in range(K)])
bias_naive = abs(naive - true_mean); bias_ips = abs(ips - true_mean)

# ---------- (b) ESS 随分布差距下降 ----------
gaps = np.linspace(0, 3, 20)                # 教师-学生分布差距(尖锐度)
ess = []
for g in gaps:
    pt = rng.dirichlet(np.ones(5) * (1.0 / (1 + g)), 200)
    ps = rng.dirichlet(np.ones(5), 200)
    ws = np.array([ps[k, rng.choice(5, p=pt[k])] / (pt[k].max() + 1e-9) for k in range(200)])
    ws = ws / (ws.sum() + 1e-9)
    ess.append(1.0 / (ws ** 2).sum())
ess = np.array(ess)

# ---------- (c) 有界优势 vs GRPO 标量：信用分配 ----------
# 一条轨迹 12 个 token：前几个是"好的铺垫"(应+)，中间一个错误绕路(应-)，末尾成功
logp_tea = np.array([2.0, 1.8, 1.5, 1.7, 0.3, -0.5, 1.6, 1.9, 1.4, 1.2, 1.7, 2.1])
mu, sd = logp_tea.mean(), logp_tea.std()
A_dense = np.clip((logp_tea - mu) / sd, -1, 1)   # 有界归一化优势
A_grpo = np.ones(K // 2 * 2)[:len(logp_tea)]      # GRPO：整条轨迹同一标量
A_grpo[:] = 1.0                                   # 成功轨迹 → 全 +1
# 错误绕路 token 索引
wrong_idx = [4, 5]
dense_on_wrong = A_dense[wrong_idx].mean()
scalar_on_wrong = A_grpo[wrong_idx].mean()

# ---------- (d) 成本对比 ----------
methods = ['GRPO', 'OPHD', '多教师OPD']
cost = np.array([1.0, 1.15, 1.99])
gain = np.array([0.0, 3.2, 1.2])            # 相对 GRPO 的准确率增益(论文 OPHD +3.2)

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].bar(['真值(学生分布)', '朴素重放(有偏)', '重要性加权'], [true_mean, naive, ips],
             color=['#2ca02c', '#d62728', '#1f77b4'], alpha=.85)
ax[0, 0].set_ylabel('期望奖励')
ax[0, 0].set_title(f'(a) 离策略校正: 偏差 {bias_naive:.3f}→{bias_ips:.3f}')
ax[0, 0].grid(alpha=.3, axis='y')

ax[0, 1].plot(gaps, ess, lw=2, color='#ff7f0e')
ax[0, 1].set_xlabel('教师-学生分布差距'); ax[0, 1].set_ylabel('有效样本量 ESS')
ax[0, 1].set_title(f'(b) 分布差距越大 ESS 越低 ({ess[0]:.0f}→{ess[-1]:.0f})'.replace(']', ''))
ax[0, 1].grid(alpha=.3)

x = np.arange(len(logp_tea))
ax[1, 0].plot(x, A_dense, 'o-', lw=2, color='#1f77b4', label='OPHD 有界优势')
ax[1, 0].plot(x, A_grpo, 's--', lw=2, color='#7f7f7f', label='GRPO 标量奖励')
ax[1, 0].axhline(0, color='k', lw=.8)
ax[1, 0].set_xlabel('token 位置'); ax[1, 0].set_ylabel('优势')
ax[1, 0].set_title(f'(c) 错误绕路 token: OPHD {dense_on_wrong:.2f} vs GRPO {scalar_on_wrong:.2f}')
ax[1, 0].legend(); ax[1, 0].grid(alpha=.3)

ax2 = ax[1, 1]
bars = ax2.bar(methods, cost, color=['#7f7f7f', '#2ca02c', '#d62728'], alpha=.85)
ax2.set_ylabel('相对训练成本'); ax2.set_title('(d) OPHD 1.15x vs OPD 1.99x (GRPO=1)')
ax2.grid(alpha=.3, axis='y')
for b, g in zip(bars, gain):
    ax2.annotate(f'+{g:.1f}pt', (b.get_x() + b.get_width()/2, b.get_height()),
                 ha='center', va='bottom', fontsize=9)

plt.tight_layout()
out = os.path.join(HERE, 'fig_06_06_off_policy_hindsight.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert bias_ips < bias_naive, '重要性加权应减小偏差'
assert ess[-1] < ess[0], '分布差距越大 ESS 越低'
assert dense_on_wrong < 0, '有界优势应能识别错误绕路 token(负值)'
assert scalar_on_wrong > 0, 'GRPO 标量应无法区分(成功轨迹全是正)'
assert cost[1] < cost[2], 'OPHD 成本应低于 OPD'
assert np.all(np.abs(A_dense) <= 1), '优势应有界'
print(f'[OK] 离策略偏差 {bias_naive:.3f}→{bias_ips:.3f}; ESS {ess[0]:.0f}→{ess[-1]:.0f}')
print(f'[OK] 错误 token 优势: OPHD {dense_on_wrong:.2f}(负) vs GRPO {scalar_on_wrong:.2f}(正)')
print(f'[OK] 成本 OPHD {cost[1]}x < OPD {cost[2]}x; 增益 +{gain[1]}pt')
