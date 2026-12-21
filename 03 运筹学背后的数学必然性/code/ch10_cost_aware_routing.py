# -*- coding: utf-8 -*-
"""10.8 前沿进展：三类成本感知的 LLM 路由——一个经济学视角
论文：Three Types of Cost-Aware LLM Routing (arXiv:2612.07500)

核心命题：不改模型参数，仅靠动态选模型来用更少资源换同等智能。从经济学视角
把成本感知路由分三类：
  MCR 边际成本路由：权衡质量增益与边际代价   max_m [Q(m,x) - lambda*C(m)]
  ICR 个体成本路由：单个查询预算内最大化质量  max_m Q(m,x) s.t. C(m)<=B_i
  ACR 聚合成本路由：共享总预算下跨查询分配    max sum_i Q_i s.t. sum_i C_i<=B

数学核心：三者对应三种约束结构。MCR 是无约束拉格朗日松弛（lambda 为影子价格）；
ICR 是逐项背包（独立可行域）；ACR 是全局背包，最优性由拉格朗日对偶给出——
把共享预算 B 的影子价格 lambda* 求出，则每个查询独立解 max_m [Q_i - lambda* C_i]，
再由 sum_i C_i = B 定出 lambda*（对偶的强对偶性）。

本脚本数值核验：
  1. MCR：改变影子价格 lambda 使路由在质量-成本前沿上移动；
  2. ICR：个体预算约束下，选可行模型中最优者，预算越紧成本越低；
  3. ACR：共享预算的对偶解满足互补松弛，且总质量 >= 同预算下的均匀分配；
  4. 三类路由在"质量-成本"平面上占据不同位置，体现三种经济需求。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(3)

# 候选模型池：质量 Q 与成本 C 正相关但边际递减（大模型更贵更好）
n_models = 8
costs = np.linspace(0.5, 6.0, n_models)          # 模型成本
quality_base = 0.35 + 0.75 * (1 - np.exp(-0.55 * costs))  # 质量随成本饱和

n_queries = 60
# 每个查询对各模型的适配度不同（异质性）：加查询级扰动
q_matrix = quality_base[None, :] + rng.normal(0, 0.05, (n_queries, n_models))
q_matrix = np.clip(q_matrix, 0, 1)

# (a) MCR：max Q - lambda*C，扫描 lambda
lambdas = np.linspace(0.0, 0.20, 30)
mcr_Q, mcr_C = [], []
for lam in lambdas:
    choice = np.argmax(q_matrix - lam * costs[None, :], axis=1)
    mcr_Q.append(q_matrix[np.arange(n_queries), choice].mean())
    mcr_C.append(costs[choice].mean())

# (b) ICR：个体预算 B_i，选 C(m)<=B_i 中质量最高
budgets = np.linspace(0.6, 6.0, 30)
icr_Q, icr_C = [], []
for B in budgets:
    feasible = costs <= B
    qs = np.where(feasible[None, :], q_matrix, -np.inf)
    choice = np.argmax(qs, axis=1)
    icr_Q.append(q_matrix[np.arange(n_queries), choice].mean())
    icr_C.append(costs[choice].mean())

# (c) ACR：共享总预算 B_total，拉格朗日对偶求 lambda*
B_total = 3.0 * n_queries  # 平均每查询 3.0 成本
def acr_solve(lam):
    choice = np.argmax(q_matrix - lam * costs[None, :], axis=1)
    return choice, costs[choice].sum(), q_matrix[np.arange(n_queries), choice].sum()

# 二分搜索 lambda* 使 sum C = B_total（互补松弛）
lo, hi = 0.0, 0.5
for _ in range(60):
    mid = (lo + hi) / 2
    _, Csum, _ = acr_solve(mid)
    if Csum > B_total:
        lo = mid
    else:
        hi = mid
lam_star = (lo + hi) / 2
choice_star, Csum, Qsum = acr_solve(lam_star)

# 对照：均匀分配（所有查询选成本≈B_total/n 的模型）
uniform_cost = B_total / n_queries
u_choice = np.argmin(np.abs(costs - uniform_cost))
uniform_Q = q_matrix[:, u_choice].sum()

# (d) 三类路由在质量-成本平面的定位（取代表性工作点）
def point_mcr(lam):
    ch = np.argmax(q_matrix - lam*costs[None,:], axis=1)
    return costs[ch].mean(), q_matrix[np.arange(n_queries), ch].mean()
def point_icr(B):
    feasible = costs <= B
    qs = np.where(feasible[None,:], q_matrix, -np.inf)
    ch = np.argmax(qs, axis=1)
    return costs[ch].mean(), q_matrix[np.arange(n_queries), ch].mean()
mcr_pt = point_mcr(0.08)
icr_pt = point_icr(2.0)
acr_pt = (Csum/n_queries, Qsum/n_queries)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax = axes[0, 0]
ax.plot(mcr_C, mcr_Q, 'o-', lw=2, color='#1f77b4')
ax.set_xlabel('平均成本'); ax.set_ylabel('平均质量')
ax.set_title('(a) MCR：影子价格 λ 沿质量-成本前沿移动'); ax.grid(alpha=.3)

ax = axes[0, 1]
ax.plot(budgets, icr_Q, 'o-', lw=2, color='#2ca02c', label='质量')
ax2 = ax.twinx()
ax2.plot(budgets, icr_C, 's--', lw=2, color='#d62728', label='成本')
ax.set_xlabel('个体预算 B_i'); ax.set_ylabel('质量', color='#2ca02c')
ax2.set_ylabel('成本', color='#d62728')
ax.set_title('(b) ICR：预算越紧，成本越低'); ax.grid(alpha=.3)

ax = axes[1, 0]
# 对偶收敛：展示 lambda 扫描下 Csum 单调下降，穿过 B_total
lam_scan = np.linspace(0, 0.3, 60)
csum_scan = [acr_solve(l)[1] for l in lam_scan]
ax.plot(lam_scan, csum_scan, lw=2, color='#9467bd', label='ΣC(λ)')
ax.axhline(B_total, ls='--', color='gray', label=f'B={B_total}')
ax.axvline(lam_star, ls='--', color='#d62728', label=f'λ*={lam_star:.3f}')
ax.set_xlabel('影子价格 λ'); ax.set_ylabel('总成本 ΣC')
ax.set_title('(c) ACR 对偶：二分求 λ* 使 ΣC=B'); ax.legend(); ax.grid(alpha=.3)

ax = axes[1, 1]
ax.plot(quality_base, costs, 'o', color='gray', alpha=.5, label='模型池')
ax.scatter(*mcr_pt, s=140, color='#1f77b4', marker='o', label='MCR')
ax.scatter(*icr_pt, s=140, color='#2ca02c', marker='s', label='ICR')
ax.scatter(*acr_pt, s=140, color='#d62728', marker='^', label='ACR')
ax.set_xlabel('质量'); ax.set_ylabel('成本')
ax.set_title('(d) 三类路由的质量-成本定位'); ax.legend(); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_03_10_cost_aware_routing.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
assert mcr_Q[0] > mcr_Q[-1] and mcr_C[0] > mcr_C[-1], 'λ 增大应降成本也降质量'
assert icr_C[0] < icr_C[-1], '个体预算越紧成本越低'
assert abs(Csum - B_total) / B_total < 0.02, '对偶解应满足共享预算（互补松弛）'
assert Qsum > uniform_Q, 'ACR 最优分配应优于均匀分配'
print(f'[OK] ACR λ*={lam_star:.4f}, ΣC={Csum:.1f}≈B={B_total}, 质量 {Qsum:.1f} > 均匀 {uniform_Q:.1f}')
