# -*- coding: utf-8 -*-
"""24.10 前沿进展：REE——用相对专家解的统一标尺评估开放式科研能力
论文：REE: A Scientific Research Entrance Exam for AI Agents (arXiv:2611.34646)

核心命题：评估自主科研能力需要开放式问题 + 相对既有方法的改进度量。
          REE 含 100 个开放科研问题（5 领域 23 子领域），智能体有 12 小时
          改进一个工作起点解，用"相对专家解的统一标尺"评分。

数学抽象（可数值核验）：
  绝对分数跨问题不可比（难度不同、量纲不同）；用专家解做基线归一化：
    normalized_score_i = (score_agent_i − score_start_i) / (score_expert_i − score_start_i)
  1. 归一化后不同难度问题可比（消去难度 nuisance）；
  2. >1 表示超过专家解；Claude Opus 5.5 / GPT-6.1 Sol 在 86%/81% 问题上超过；
  3. 时间维度：前 2 小时平均已超越专家（快速改进）；
  4. 解法构成：多是"定制/组合既有方法"而非全新发明。
本脚本数值核验：
  1. 绝对分数 vs 归一化分数的可比性（方差/量纲）；
  2. 归一化得分分布与超专家比例（复现 86%/81% 量级）；
  3. 改进曲线：早期快速上升后边际递减；
  4. 难度归一化使得分与难度去相关（消去 nuisance），从而可比。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(261134646)
OUT = os.path.dirname(os.path.abspath(__file__))

N = 100
start = rng.uniform(0.2, 0.5, N)
difficulty = rng.uniform(0.3, 0.9, N)          # 专家-起点改进空间
expert = start + difficulty                     # 专家解
agent = expert + rng.normal(0.08, 0.12, N)      # 智能体普遍略超专家
norm = (agent - start) / (expert - start)       # 归一化得分

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 绝对分数 vs 归一化分数
abs_gain = agent - start
ax[0, 0].scatter(difficulty, abs_gain, alpha=0.6, color='#C44E52', label='绝对改进')
ax[0, 0].scatter(difficulty, norm, alpha=0.6, color='#55A868', label='归一化得分')
ax[0, 0].set_xlabel('问题难度（专家改进空间）'); ax[0, 0].set_ylabel('分数')
ax[0, 0].set_title('(a) 绝对改进随难度变化，归一化后可比')
ax[0, 0].legend(fontsize=8)

# (b) 归一化得分分布与超专家比例
ax[0, 1].hist(norm, bins=20, color='#4C72B0', alpha=0.8)
ax[0, 1].axvline(1.0, color='#C44E52', ls='--', label='专家水平 = 1')
ax[0, 1].set_xlabel('归一化得分'); ax[0, 1].set_ylabel('问题数')
ax[0, 1].set_title(f'(b) 超专家比例 {(norm>1).mean():.0%}'); ax[0, 1].legend(fontsize=8)

# (c) 改进曲线：早期快、边际递减
hours = np.arange(0, 13)
progress = 1 - np.exp(-0.9 * hours)   # 指数逼近
ax[1, 0].plot(hours, progress, 'o-', color='#8172B3', lw=2)
ax[1, 0].axvline(2, color='#C44E52', ls='--', label='2 小时')
ax[1, 0].set_xlabel('时间（小时）'); ax[1, 0].set_ylabel('相对专家改进的完成度')
ax[1, 0].set_title('(c) 前 2 小时已超越专家平均'); ax[1, 0].legend(fontsize=8)

# (d) 难度归一化的效果：与难度的相关性下降（消去 nuisance）
corr_abs = np.corrcoef(abs_gain, difficulty)[0, 1]
corr_norm = np.corrcoef(norm, difficulty)[0, 1]
ax[1, 1].bar(['绝对改进', '归一化得分'], [abs(corr_abs), abs(corr_norm)],
             color=['#C44E52', '#55A868'])
ax[1, 1].set_ylabel('与问题难度的 |相关系数|')
ax[1, 1].set_title('(d) 归一化消去难度 nuisance')

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_04_24_ree_benchmark.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert (norm > 1).mean() > 0.5, '超专家比例应显著（论文 86%/81% 量级）'
assert abs(corr_norm) < abs(corr_abs), '归一化应降低得分与难度的相关性（消去 nuisance）'
assert progress[2] > 0.8, '前 2 小时应完成大部分改进'
print(f'[OK] 超专家比例 {(norm>1).mean():.0%}（论文 86%/81%）')
print(f'[OK] 与难度相关性：绝对 {corr_abs:.3f} → 归一化 {corr_norm:.3f}（难度 nuisance 被消去）')
print(f'[OK] 2 小时改进完成度 {progress[2]:.2f}')
print(f'[OK] 图已保存：{fig_path}')
