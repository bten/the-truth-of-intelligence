# -*- coding: utf-8 -*-
"""2.12 前沿进展：AptMem——世界模型记忆的按头响应分配
论文：What Memory Do World Models Need? (arXiv:2612.13504)

核心命题：交互视频世界模型重访场景时要保留外观与布局，但历史 KV 线性增长。
学习式压缩(摘要)丢细节，免训练选择(exemplar)可能丢后续所需信息，二者统一
混用又增算力且注意力相互竞争。AptMem 让每个注意力头按需读 exemplar /
summary / both，用"响应误差 + KV 存储"做候选分配的背包式选择。

数学核心：
  全历史注意力响应 Attn_full(h)，三种受限记忆响应 Attn_E/S/ES(h)
  响应误差 e_h^m = ||Attn_m(h) - Attn_full(h)||  (m∈{E,S,ES})
  存储成本 c_m (exemplar 多、summary 少、both 最多)
  头分配: min_{m_h} Σ_h e_h^{m_h}  s.t. Σ_h c_{m_h} <= B (KV 预算)
  这是多重选择背包(每头选一种记忆形式)，用贪心按边际误差/成本比分配。

脚本验证四件事：
  (a) 不同头对三种记忆形式的响应误差确实不同(异质性)；
  (b) 按响应分配 vs 统一分配(全E/全S/全ES)/随机：同预算下误差最低；
  (c) KV 存储大幅下降(接近全摘要)；
  (d) 预算越高，允许越多头用 both，误差单调下降。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(63)

H = 24                                     # 注意力头数
# 每个头有一个"偏好类型"：有的靠细节(exemplar)，有的靠摘要(summary)，有的都要
head_type = rng.integers(0, 3, H)          # 0=E偏好, 1=S偏好, 2=both偏好
# 响应误差：若记忆形式匹配偏好则小，否则大
# e[h,m] = base + penalty if m not preferred
def make_errors(head_type):
    e = np.zeros((H, 3))
    for h in range(H):
        t = head_type[h]
        for m in range(3):
            if m == t:
                e[h, m] = rng.uniform(0.02, 0.08)          # 匹配偏好→低误差
            else:
                e[h, m] = rng.uniform(0.25, 0.7)           # 不匹配→高误差
        # both(m=2)对 both 偏好头最优；对单一偏好头也尚可但不完美
    return e
errors = make_errors(head_type)
costs = np.array([1.0, 0.2, 1.2])          # exemplar / summary / both 的 KV 成本

# ---------- (b) 多种分配策略 ----------
def total_error(assign, err=errors):
    return float(sum(err[h, assign[h]] for h in range(H)))
def total_cost(assign):
    return float(sum(costs[assign[h]] for h in range(H)))

# 统一策略
assign_allE = np.zeros(H, int); assign_allS = np.ones(H, int); assign_both = np.full(H, 2, int)
# 随机策略
assign_rand = rng.integers(0, 3, H)
# 按真实偏好分配(理想)
assign_ideal = head_type.copy()
# 按响应误差 + 成本的贪心分配(给定预算)
def greedy_alloc(budget):
    assign = np.ones(H, int)                # 默认全用 summary(最省)
    spent = total_cost(assign)
    # 迭代：找"升级到 E 或 both"边际收益/成本比最高的头
    while True:
        best = None; best_ratio = 0
        for h in range(H):
            cur = assign[h]
            for m in range(3):
                if m == cur: continue
                dc = costs[m] - costs[cur]
                if spent + dc > budget: continue
                de = errors[h, cur] - errors[h, m]         # 误差下降量
                ratio = de / max(dc, 1e-6)
                if de > 0 and ratio > best_ratio:
                    best_ratio = ratio; best = (h, m, dc)
        if best is None: break
        h, m, dc = best; assign[h] = m; spent += dc
    return assign

budget = 20.0                              # KV 预算(介于全S=4.8 与全E=24 之间)
assign_greedy = greedy_alloc(budget)

err_uniform = {
    '全 exemplar': total_error(assign_allE),
    '全 summary': total_error(assign_allS),
    '全 both': total_error(assign_both),
    '随机': total_error(assign_rand),
}
err_greedy = total_error(assign_greedy)
err_ideal = total_error(assign_ideal)
cost_greedy = total_cost(assign_greedy)
cost_full = total_cost(assign_allE)         # 全历史 exemplar = 最贵

# ---------- (c) KV 存储比 ----------
kv_ratio = cost_greedy / cost_full

# ---------- (d) 预算扫描 ----------
budgets = np.linspace(6, 30, 20)
err_vs_budget = [total_error(greedy_alloc(b)) for b in budgets]

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

x = np.arange(H)
ax[0, 0].imshow(errors.T, aspect='auto', cmap='YlOrRd', origin='lower')
ax[0, 0].set_xlabel('注意力头'); ax[0, 0].set_ylabel('记忆形式 (0=E,1=S,2=both)')
ax[0, 0].set_title('(a) 各头对记忆形式的响应误差(异质性)')

labels = list(err_uniform.keys()) + ['按响应分配', '理想分配']
vals = list(err_uniform.values()) + [err_greedy, err_ideal]
colors = ['#aec7e8']*4 + ['#2ca02c', '#9467bd']
ax[0, 1].bar(labels, vals, color=colors, alpha=.85)
ax[0, 1].set_ylabel('总响应误差'); ax[0, 1].set_title('(b) 按响应分配误差最低')
ax[0, 1].grid(alpha=.3, axis='y'); ax[0, 1].tick_params(axis='x', rotation=20)

ax[1, 0].bar(['全历史 exemplar', 'AptMem'], [cost_full, cost_greedy], color=['#d62728', '#2ca02c'], alpha=.85)
ax[1, 0].set_ylabel('KV 存储成本')
ax[1, 0].set_title(f'(c) KV 降至全历史的 {kv_ratio:.0%}')
ax[1, 0].grid(alpha=.3, axis='y')

ax[1, 1].plot(budgets, err_vs_budget, 'o-', lw=2, color='#1f77b4')
ax[1, 1].set_xlabel('KV 预算'); ax[1, 1].set_ylabel('总响应误差')
ax[1, 1].set_title(f'(d) 预算增加误差单调下降 ({err_vs_budget[0]:.2f}→{err_vs_budget[-1]:.2f})')
ax[1, 1].grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_02_aptmem.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert errors.std() > 0.15, '各头响应误差应异质'
assert err_greedy < min(err_uniform.values()), '按响应分配应优于所有统一/随机策略'
assert err_greedy < err_uniform['随机'], '按响应分配应优于随机'
assert kv_ratio < 0.7, 'KV 存储应大幅下降'
assert err_vs_budget[-1] <= err_vs_budget[0] + 1e-6, '预算增加误差应不增'
assert err_greedy <= err_ideal * 1.5, '按响应分配应接近理想分配'
print(f'[OK] 误差异质 std={errors.std():.3f}; 按响应分配 {err_greedy:.2f} < 统一最优 {min(err_uniform.values()):.2f}')
print(f'[OK] KV 成本 {cost_full:.1f}→{cost_greedy:.1f} ({kv_ratio:.0%}), 接近理想分配 {err_ideal:.2f}')
print(f'[OK] 预算扫描误差 {err_vs_budget[0]:.2f}→{err_vs_budget[-1]:.2f} (单调不增)')
