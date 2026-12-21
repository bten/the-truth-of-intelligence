# -*- coding: utf-8 -*-
"""24.12 前沿进展：DejaVuBench——智能体能否在超长程中从经验中学习
论文：DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons? (arXiv:2612.10884)

核心命题：6 个超长程任务套件的智能体记忆基准，单次运行处理 6-35M 新 token
（远超 1M 上下文窗口）。对比 in-context learning 与外部记忆系统，发现记忆机制
不可靠：跨 seed 成功率方差极大（保留的经验不同导致持续性能差），外部记忆降低
探索成本却不稳定提升成功率，基于记忆的自我改进无保证。

数学核心：把"记忆可靠性"量化为跨 seed 方差，并做方差分解：
  Var(success) = Var_seed(保留的经验) + Var_其他
若记忆机制有效，则保留经验越多成功率越高，且跨 seed 方差应小；论文发现
跨 seed 方差大、保留经验与性能差距存在持续因果链——说明记忆受随机性主导。

本脚本数值核验：
  1. 跨 seed 成功率方差：记忆系统 vs 无记忆(ICL)；
  2. 保留经验质量与性能提升的相关性（有记忆但相关性弱）；
  3. 外部记忆降低探索成本但不稳定提升成功率；
  4. 自我改进随重复尝试的收益不保证（有的 seed 负收益）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(8)

# (a) 跨 seed 成功率：记忆系统方差大 vs ICL 方差小
n_seeds = 40
succ_memory = np.clip(rng.normal(0.55, 0.22, n_seeds), 0, 1)
succ_icl = np.clip(rng.normal(0.42, 0.07, n_seeds), 0, 1)

# (b) 保留经验质量 vs 性能提升：相关性弱（记忆不可靠）
quality = rng.uniform(0, 1, n_seeds)
gain = 0.15 * quality + rng.normal(0, 0.18, n_seeds)   # 大噪声淹没信号
corr = np.corrcoef(quality, gain)[0, 1]

# (c) 外部记忆：探索成本下降，但成功率方差不减
trials = np.arange(1, 21)
cost_no_mem = 100 * np.exp(-trials / 8) + 20
cost_ext_mem = 60 * np.exp(-trials / 8) + 12          # 成本更低
# 成功率：外部记忆平均略高但方差大
succ_ext_mean = 0.5 + 0.1 * (1 - np.exp(-trials / 6))
succ_ext_std = 0.20                                    # 方差不减

# (d) 自我改进：重复尝试的收益，多个 seed 有的负收益
attempts = np.arange(1, 11)
self_improve_seeds = []
for s in range(8):
    drift = rng.normal(0.02, 0.05)                     # 每 seed 倾向不同
    curve = np.clip(0.3 + drift * attempts + rng.normal(0, 0.02, len(attempts)), 0, 1)
    self_improve_seeds.append(curve)
self_improve_seeds = np.array(self_improve_seeds)
neg_fraction = np.mean(self_improve_seeds[:, -1] < self_improve_seeds[:, 0])

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax = axes[0, 0]
ax.scatter(rng.normal(1, 0.05, n_seeds), succ_memory, alpha=.6, color='#d62728', label=f'记忆 σ={succ_memory.std():.2f}')
ax.scatter(rng.normal(2, 0.05, n_seeds), succ_icl, alpha=.6, color='#2ca02c', label=f'ICL σ={succ_icl.std():.2f}')
ax.set_xticks([1, 2]); ax.set_xticklabels(['外部记忆', 'ICL'])
ax.set_ylabel('跨 seed 成功率'); ax.set_title('(a) 记忆机制跨 seed 方差更大'); ax.legend(); ax.grid(alpha=.3, axis='y')

ax = axes[0, 1]
ax.scatter(quality, gain, alpha=.6, color='#9467bd')
z = np.polyfit(quality, gain, 1); xs = np.linspace(0, 1, 20)
ax.plot(xs, np.polyval(z, xs), 'r--', lw=2)
ax.set_xlabel('保留经验质量'); ax.set_ylabel('性能提升')
ax.set_title(f'(b) 经验质量—性能相关性弱 r={corr:.2f}'); ax.grid(alpha=.3)

ax = axes[1, 0]
ax.plot(trials, cost_no_mem, 'o-', lw=2, color='#d62728', label='无记忆成本')
ax.plot(trials, cost_ext_mem, 's-', lw=2, color='#2ca02c', label='外部记忆成本')
ax.set_xlabel('尝试次数'); ax.set_ylabel('探索成本'); ax.set_title('(c) 外部记忆降低探索成本'); ax.legend(); ax.grid(alpha=.3)

ax = axes[1, 1]
for c in self_improve_seeds:
    ax.plot(attempts, c, lw=1.2, alpha=.7)
ax.set_xlabel('同一任务重复尝试次数'); ax.set_ylabel('成功率')
ax.set_title(f'(d) 自我改进不保证：{neg_fraction:.0%} 的 seed 负收益'); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_04_24_dejavubench.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
assert succ_memory.std() > succ_icl.std() * 2, '记忆系统跨 seed 方差应显著更大'
assert abs(corr) < 0.5, '经验质量与性能相关性应较弱'
assert cost_ext_mem[-1] < cost_no_mem[-1], '外部记忆应降低探索成本'
assert neg_fraction > 0, '应存在负收益的 seed（自我改进不保证）'
print(f'[OK] 跨seed σ: 记忆 {succ_memory.std():.3f} vs ICL {succ_icl.std():.3f}; 相关性 r={corr:.2f}; 负收益seed {neg_fraction:.0%}')
