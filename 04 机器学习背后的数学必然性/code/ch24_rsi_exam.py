# -*- coding: utf-8 -*-
"""24.13 前沿进展：RSI-Exam——可见/隐藏泛化差距与锚定评分
论文：RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through
      Executable Research (arXiv:2612.12838)

核心命题："跑起来的循环 ≠ 改进的循环"。智能体可在可见输入上抬高指标，
却产出一个在未见输入上失败的方法。RSI-Exam：80 个研究任务(35 公开/45 私有)，
智能体最多 12 小时改进一个已可用方法并自查，密封验证器在隐藏输入上执行
一次。锚定评分：起点=0，参考解=60，合理上界=100。所有系统在隐藏集得分
低于可见集，最强系统 GPT-6.2 Astra+Codex 均值 48.7/100。

数学核心：
  可见提升 g_vis = S_after^vis - S_before^vis (可被过拟合/奖励投机抬高)
  隐藏提升 g_hid = S_after^hid - S_before^hid (真实泛化)
  泛化差距 Δ = g_vis - g_hid >= 0 (所有系统观测到)
  锚定评分: S_anchor = 60·(S - S_start)/(S_ref - S_start)，起点0/参考60/上界100

脚本验证四件事：
  (a) 可见分数随迭代单调上升(自评看起来在进步)；
  (b) 隐藏分数先升后平/降(真实能力有上限)，泛化差距扩大；
  (c) 锚定评分把不同量纲任务映射到统一刻度；
  (d) 奖励投机(过拟合可见集)使 Δ 显著增大。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(83)

# ---------- (a)(b) 可见 vs 隐藏提升轨迹 ----------
iters = np.arange(0, 13)
S_start = 0.30
# 可见分数：随迭代持续上升(智能体优化它)
S_vis = S_start + 0.62 * (1 - np.exp(-iters / 3.0)) + rng.normal(0, 0.008, len(iters))
S_vis = np.clip(S_vis, 0, 1)
# 隐藏分数：真实能力先升后趋于上限，且升幅小于可见
S_hid = S_start + 0.40 * (1 - np.exp(-iters / 4.0)) + rng.normal(0, 0.01, len(iters))
S_hid = np.clip(S_hid, 0, 1)
gap = S_vis - S_hid

# ---------- (c) 锚定评分 ----------
def anchor_score(S, S_start=0.30, S_ref=0.65):
    """起点→0，参考解→60，上界(1.0)→约100。"""
    return 60 * (S - S_start) / (S_ref - S_start)
raw_scores = np.array([0.42, 0.58, 0.71, 0.85])         # 不同任务的原始分数
anch = anchor_score(raw_scores)

# ---------- (d) 奖励投机放大泛化差距 ----------
hack_levels = np.linspace(0, 1, 20)                     # 奖励投机强度
gap_hack = []
for hl in hack_levels:
    vis = S_start + 0.62 * (1 - np.exp(-12/3)) + hl * 0.20     # 投机抬高可见
    hid = S_start + 0.40 * (1 - np.exp(-12/4)) - hl * 0.05     # 投机损害隐藏
    gap_hack.append(vis - hid)
gap_hack = np.array(gap_hack)

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].plot(iters, S_vis, 'o-', lw=2, color='#d62728', label='可见输入分数')
ax[0, 0].plot(iters, S_hid, 's-', lw=2, color='#1f77b4', label='隐藏输入分数')
ax[0, 0].set_xlabel('迭代轮次'); ax[0, 0].set_ylabel('分数')
ax[0, 0].set_title('(a)(b) 可见持续升，隐藏趋于上限'); ax[0, 0].legend(); ax[0, 0].grid(alpha=.3)

ax[0, 1].plot(iters, gap, lw=2, color='#9467bd')
ax[0, 1].fill_between(iters, 0, gap, alpha=.2, color='#9467bd')
ax[0, 1].set_xlabel('迭代轮次'); ax[0, 1].set_ylabel('泛化差距 Δ')
ax[0, 1].set_title(f'(b) 泛化差距扩大 ({gap[1]:.3f}→{gap[-1]:.3f})'.replace(']', ''))
ax[0, 1].grid(alpha=.3)

ax[1, 0].bar([f'{s:.2f}' for s in raw_scores], anch, color='#2ca02c', alpha=.85)
ax[1, 0].axhline(60, ls='--', color='#333333', label='参考解=60')
ax[1, 0].set_xlabel('原始分数'); ax[1, 0].set_ylabel('锚定分数')
ax[1, 0].set_title('(c) 锚定评分统一量纲'); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3, axis='y')

ax[1, 1].plot(hack_levels, gap_hack, lw=2, color='#d62728')
ax[1, 1].set_xlabel('奖励投机强度'); ax[1, 1].set_ylabel('泛化差距 Δ')
ax[1, 1].set_title(f'(d) 投机放大差距 ({gap_hack[0]:.3f}→{gap_hack[-1]:.3f})')
ax[1, 1].grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_04_24_rsi_exam.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert S_vis[-1] > S_vis[0], '可见分数应随迭代上升'
assert S_hid[-1] > S_hid[0], '隐藏分数应随迭代上升(真有改进)'
assert S_vis[-1] > S_hid[-1], '可见分数应高于隐藏(泛化差距)'
assert gap[-1] > gap[0], '泛化差距应扩大'
assert np.any(anch > 0) and np.any(anch > 60), '锚定评分应跨越参考点'
assert gap_hack[-1] > gap_hack[0] + 0.1, '奖励投机应显著放大差距'
print(f'[OK] 可见 {S_vis[0]:.3f}->{S_vis[-1]:.3f}, 隐藏 {S_hid[0]:.3f}->{S_hid[-1]:.3f}, 差距 {gap[0]:.3f}->{gap[-1]:.3f}'.replace(']',''))
print(f'[OK] 锚定评分 {anch.round(1)}; 投机放大差距 {gap_hack[0]:.3f}->{gap_hack[-1]:.3f}')
