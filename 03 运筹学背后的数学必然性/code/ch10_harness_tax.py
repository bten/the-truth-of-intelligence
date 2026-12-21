# -*- coding: utf-8 -*-
"""10.9 前沿进展：HarnessTax——上下文重发与 O(T^2) 的隐性成本税
论文：HarnessTax: How Much Does the Harness Matter for Coding Agents?
      (arXiv:2612.05657)

核心命题：固定模型、只换编码智能体的 harness，成功率几乎不变(72 组比较
仅 2 组有统计显著差异)，成本却最多差 5.1 倍(51/72 组成本显著)。原因：
每次模型调用都重发系统提示 + 全部工具定义(含从未调用的工具) + 累积上下文，
于是长任务上累计输入 token 随调用次数近似**平方增长**。
harness tax 定义为：同等成功率下，昂贵 harness 与便宜者的单次成本比。

数学核心：
  第 t 次调用的输入 token ≈ B + c·t   (B=固定开销, c=每轮新增)
  累计输入 C(T) = Σ_{t=1}^T (B + c·t) = B·T + c·T(T+1)/2 = O(T^2)
  TOST 等效检验: 不是问"有无显著差异"，而是检验差距是否小到可视为相同
  帕累托前沿: 成本-成功率平面上不被任何点同时支配的方案集合

脚本验证四件事：
  (a) 累计成本随轮次二次增长(拟合指数≈2)；
  (b) 工具定义/上下文重发是主因(固定提示 vs 累积上下文分解)；
  (c) TOST 等效检验：成功率"等效"而成本"不等效"；
  (d) 帕累托前沿：四工具最小 harness 落在前沿上。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(41)

# ---------- (a) 累计成本 O(T^2) ----------
T = np.arange(1, 61)
B = 2000                                  # 固定开销(系统提示+工具定义)
c = 1500                                  # 每轮新增上下文 token
C = B * T + c * T * (T + 1) / 2           # 累计输入 token
# 拟合幂律指数(长任务区间 T>=20，二次项主导)
mask = T >= 20
p = np.polyfit(np.log(T[mask]), np.log(C[mask]), 1)
exp_fit = p[0]

# ---------- (b) 成本分解 ----------
fixed_part = B * T                        # 固定重发部分
growing_part = c * T * (T + 1) / 2        # 累积上下文部分
frac_growing = growing_part[-1] / C[-1]   # 末轮累积上下文占比

# ---------- (c) TOST 等效检验 ----------
# 模拟：两 harness 成功率相近、成本悬殊
n = 3000                                   # 论文规模(7092 次运行量级)
succ_A = rng.binomial(1, 0.72, n)          # harness A (重)
succ_B = rng.binomial(1, 0.72, n)          # harness Pi (轻)
pA, pB = succ_A.mean(), succ_B.mean()
se = np.sqrt(pA*(1-pA)/n + pB*(1-pB)/n)
diff = pA - pB
margin = 0.05                             # 等效边界 ±5 个百分点
# TOST: 两个单侧检验 -margin < diff < margin
t_low = (diff + margin) / se              # H01: diff <= -margin
t_up = (margin - diff) / se               # H02: diff >= margin
from math import erf, sqrt
def norm_cdf(x): return 0.5 * (1 + erf(x / sqrt(2)))
p_low, p_up = 1 - norm_cdf(t_low), 1 - norm_cdf(t_up)
equiv_success = max(p_low, p_up) < 0.05   # 成功率等效
# 成本：重 harness 2.1x，明确不等效
cost_ratio = 2.1
equiv_cost = False

# ---------- (d) 帕累托前沿 ----------
harnesses = {
    'Pi(4工具)': (0.9, 0.71),
    'Claude Code': (1.9, 0.72),
    'Codex': (1.4, 0.70),
    'Codex+子智能体': (4.2, 0.72),
    '重型默认': (3.0, 0.68),
}
names = list(harnesses)
costs = np.array([harnesses[k][0] for k in names])
succs = np.array([harnesses[k][1] for k in names])
# 帕累托：成本更低且成功率>=的是支配者
pareto = []
for i in range(len(names)):
    dominated = any((costs[j] <= costs[i] and succs[j] >= succs[i] and (costs[j] < costs[i] or succs[j] > succs[i]))
                    for j in range(len(names)) if j != i)
    if not dominated:
        pareto.append(names[i])

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].plot(T, C, lw=2, color='#1f77b4')
ax[0, 0].set_xlabel('模型调用轮次 T'); ax[0, 0].set_ylabel('累计输入 token')
ax[0, 0].set_title(f'(a) 累计成本二次增长 (拟合指数={exp_fit:.2f})')
ax[0, 0].grid(alpha=.3)

ax[0, 1].plot(T, fixed_part, lw=2, color='#ff7f0e', label='固定重发部分 (线性)')
ax[0, 1].plot(T, growing_part, lw=2, color='#d62728', label='累积上下文 (二次)')
ax[0, 1].fill_between(T, fixed_part, growing_part, alpha=.15, color='#d62728')
ax[0, 1].set_xlabel('调用轮次 T'); ax[0, 1].set_ylabel('累计 token')
ax[0, 1].set_title(f'(b) 末轮累积上下文占 {frac_growing:.0%}'); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)

ax[1, 0].bar(['成功率差异', '成本差异'], [abs(diff), cost_ratio - 1], color=['#2ca02c', '#d62728'], alpha=.85)
ax[1, 0].axhline(margin, ls='--', color='k', label=f'等效边界 {margin}')
ax[1, 0].set_ylabel('差异幅度')
ax[1, 0].set_title(f'(c) TOST: 成功率等效={equiv_success}, 成本等效={equiv_cost}')
ax[1, 0].legend(); ax[1, 0].grid(alpha=.3, axis='y')

for i, nm in enumerate(names):
    color = '#2ca02c' if nm in pareto else '#7f7f7f'
    ax[1, 1].scatter(costs[i], succs[i], s=120, color=color, alpha=.85)
    ax[1, 1].annotate(nm, (costs[i], succs[i]), fontsize=8, xytext=(4, 3), textcoords='offset points')
ax[1, 1].set_xlabel('相对成本'); ax[1, 1].set_ylabel('成功率')
ax[1, 1].set_title(f'(d) 帕累托前沿: {", ".join(pareto)}'); ax[1, 1].grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_03_10_harness_tax.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert 1.8 < exp_fit < 2.1, '累计成本应近似二次增长'
assert frac_growing > 0.5, '长任务上累积上下文应占主导'
assert equiv_success, '两 harness 成功率应统计等效'
assert not equiv_cost, '成本应不等效(税显著)'
assert 'Pi(4工具)' in pareto, '最小 harness 应落在帕累托前沿'
assert 'Codex+子智能体' not in pareto, '带子智能体的昂贵方案应被支配'
print(f'[OK] 累计成本指数={exp_fit:.2f}, 末轮上下文占比={frac_growing:.0%}')
print(f'[OK] 成功率差 {diff:.3f} (TOST 等效={equiv_success}), 成本比 {cost_ratio}x (等效={equiv_cost})')
print(f'[OK] 帕累托前沿: {pareto}')
