# -*- coding: utf-8 -*-
"""24.8 前沿进展：H-GATE——把精度-延迟权衡锚定到人类参考
论文：Time to Ground: Can GUI Grounding Match Human Efficiency? (arXiv:2611.41659)

核心命题：GUI 智能体靠"延长推理、放大裁剪"追求精度，但延迟代价巨大，而这一
权衡此前缺乏人类参照的评估。Time to Ground 提出 SS-E 基准（9160 任务、36 场景）
与 H-GATE 指标（Human-referenced Grounding Accuracy-Time Efficiency），把每个任务的
精度与延迟同时对照人类专家完成时间。

数学抽象：对任务 $i$，设人类专家时间 $T_i^h$、智能体时间 $T_i^a$、精度 $A_i$。
定义时间效率比 $e_i=T_i^h/T_i^a$（>1 表示比人快），H-GATE 把精度与效率按人类参考
组合成一个标量，典型形式类似

$$\\mathrm{H\\mbox{-}GATE}=\\frac{1}{N}\\sum_i A_i\\cdot\\phi\\!\\left(\\frac{T_i^h}{T_i^a}\\right),$$

其中 $\\phi$ 是饱和函数（如 $\\min(1,\\cdot)$ 或逻辑斯蒂），防止无限快被过度奖励。
这不是简单的 $A/T$——因为不同任务难度不同，必须用人类时间 $T_i^h$ 做归一化基准。
这与本书"评估指标设计"的主题一致：**好的指标必须把 nuisance（任务难度、设备差异）
归一化掉，只留下要测的东西**。

本脚本数值核验：
  1. 精度相同但延迟不同的策略，H-GATE 能区分（而纯精度不能）；
  2. 人类参考时间归一化消除任务难度差异；
  3. 精度-延迟帕累托前沿：过度推理（高精高延迟）未必最优。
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

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261203)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 模拟 6 个策略：精度、延迟（秒）、以及任务的人类参考时间
strategies = ['快但糙', '均衡', '慢而精', '过度推理', 'MoE 高效', '人类专家']
accuracy = np.array([0.62, 0.78, 0.86, 0.87, 0.80, 0.90])
latency = np.array([0.8, 1.6, 4.2, 7.5, 1.3, 1.5])
T_human = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 1.5])   # 人类参考时间（归一化基准）

def phi(ratio):
    return np.minimum(ratio, 1.0)   # 饱和：比人快不额外加分

hgate = accuracy * phi(T_human / latency)

# (a) 纯精度无法区分"慢而精"与"过度推理"，H-GATE 可以
ax = axes[0, 0]
x = np.arange(len(strategies))
ax.plot(x, accuracy, 'o-', lw=2, color='#d62728', label='纯精度')
ax.plot(x, hgate, 's-', lw=2, color='#2ca02c', label='H-GATE')
ax.set_xticks(x); ax.set_xticklabels(strategies, rotation=15, fontsize=9)
ax.set_ylabel('分数'); ax.set_title('(a) H-GATE 惩罚高延迟的"过度推理"'); ax.legend(); ax.grid(alpha=.3)

# (b) 精度-延迟帕累托前沿
ax = axes[0, 1]
ax.scatter(latency[:-1], accuracy[:-1], s=80, color='#1f77b4', zorder=3)
for i, s in enumerate(strategies[:-1]):
    ax.annotate(s, (latency[i], accuracy[i]), fontsize=8,
                xytext=(3, 3), textcoords='offset points')
ax.axhline(accuracy[-1], color='k', ls='--', alpha=.5, label='人类精度')
ax.axvline(T_human[0], color='#2ca02c', ls='--', alpha=.5, label='人类时间')
ax.set_xlabel('延迟（秒）'); ax.set_ylabel('精度'); ax.set_title('(b) 精度-延迟平面与人类参考')
ax.legend(); ax.grid(alpha=.3)

# (c) 人类参考时间归一化的作用：不同难度任务
ax = axes[1, 0]
task_difficulty = np.array([0.5, 1.0, 2.0, 4.0])  # 人类完成时间（相对）
agent_time = np.array([0.6, 1.2, 3.0, 8.0])
raw_eff = 1 / agent_time
norm_eff = task_difficulty / agent_time
ax.plot(task_difficulty, raw_eff, 'o-', lw=2, color='#d62728', label='未归一化 $1/T_a$')
ax.plot(task_difficulty, norm_eff, 's-', lw=2, color='#2ca02c', label='人类参考 $T_h/T_a$')
ax.set_xlabel('任务难度（人类时间 $T_h$）'); ax.set_ylabel('效率分')
ax.set_title('(c) 人类参考归一化消除难度 nuisance'); ax.legend(); ax.grid(alpha=.3)

# (d) 视觉 token 预算 vs 效率（论文发现：适度降低提升效率，激进降低损害精度）
ax = axes[1, 1]
budget = np.array([1.0, 0.75, 0.5, 0.25, 0.1])
acc_vs = np.array([0.86, 0.85, 0.82, 0.70, 0.45])
lat_vs = np.array([4.2, 3.0, 2.1, 1.4, 1.1])
eff_vs = acc_vs * phi(T_human[0] / lat_vs)
ax.plot(budget, acc_vs, 'o-', lw=2, color='#d62728', label='精度')
ax.plot(budget, eff_vs, 's-', lw=2, color='#2ca02c', label='H-GATE 效率')
ax.set_xlabel('视觉 token 预算比例'); ax.set_ylabel('分数')
ax.set_title('(d) 适度降低预算改善效率，激进降低损害精度'); ax.legend(); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_04_24_hgate_efficiency.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'[OK] 过度推理策略精度 {accuracy[3]:.2f} 但 H-GATE 仅 {hgate[3]:.2f}')
print(f'[OK] MoE 高效策略 H-GATE {hgate[4]:.2f} 超过慢而精 {hgate[2]:.2f}')
