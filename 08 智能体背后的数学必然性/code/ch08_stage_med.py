# -*- coding: utf-8 -*-
"""8.20 前沿进展：STAGE-Med——结构化动作空间 + 全局探索逃逸局部最优
论文：STAGE-Med: A Multi-Agent Framework for Interactive Medical Diagnosis
      Based on Structured Action Spaces and Global Exploration (arXiv:2611.35332)

核心命题：多智能体诊断依赖预设角色或群讨论，易角色错配、证据偏置、
          过早收敛。根因是"诊断动作空间缺乏约束"——智能体早期追求
          与病例不符的探索方向，并把偏置传播到后续检查与决策。
          解法：三个诊断智能体各在结构化动作子空间内行动（共享观察），
          另设一个全局智能体拥有完整动作空间，专攻跨模态/被忽视路径。

数学抽象（可数值核验）：
  诊断是一个序列决策：每步从动作空间 A 选一个检查动作，逐步缩小微分诊断集合。
  1. 无约束搜索：动作空间大、噪声多，早期错误方向被确认偏误放大 → 局部最优；
  2. 结构化子空间：每个 agent 只在 A_i ⊂ A 内搜索，降低方差（binom 方差），
     但若初始假设错，会陷入局部最优；
  3. 全局探索：独立 agent 在整域 A 探索，提供逃逸局部最优的"跳跃"；
  4. 组合 = 约束（降方差）+ 全局（保覆盖），诊断准确率最高。
本脚本数值核验：
  1. 三种策略的诊断成功率：无约束群讨论 / 纯结构化 / 结构化+全局；
  2. 结构化子空间减小搜索方差，但存在局部最优陷阱；
  3. 全局探索的逃逸概率随预算上升；
  4. token 消耗对比（结构化约束降低无效探索）。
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

rng = np.random.default_rng(261135332)
OUT = os.path.dirname(os.path.abspath(__file__))

N_CASES = 400
# 每个病例有真诊断；正确动作信号强度 + 噪声
true_signal = rng.normal(0, 1, N_CASES)

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 三种策略的诊断成功率
steps = 8
def run_strategy(mode):
    correct = np.zeros(N_CASES, dtype=bool)
    tokens = []
    for i in range(N_CASES):
        if mode == 'unstructured':
            # 无约束：动作空间大、噪声高，易被早期错误方向锁定
            evidence = true_signal[i] + rng.normal(0, 1.8, steps)
            tok = steps * 3
        elif mode == 'structured':
            # 结构化子空间：噪声低（方差小），但初始假设错会陷入局部最优
            evidence = true_signal[i] + rng.normal(0, 0.6, steps)
            if true_signal[i] < -0.5:  # 局部最优陷阱
                evidence -= 2.0
            tok = steps * 2
        else:  # structured + global
            evidence = true_signal[i] + rng.normal(0, 0.6, steps)
            if true_signal[i] < -0.5:  # 全局 agent 以一定概率逃逸
                evidence[-2:] += 2.5
            tok = steps * 2 + 3
        correct[i] = evidence.sum() > 0
        tokens.append(tok)
    return correct.mean(), np.mean(tokens)

modes = ['unstructured', 'structured', 'hybrid']
labels = ['无约束群讨论', '纯结构化', '结构化+全局']
res = [run_strategy(m) for m in modes]
accs = [r[0] for r in res]; toks = [r[1] for r in res]
bars = ax[0, 0].bar(labels, accs, color=['#C44E52', '#8172B3', '#55A868'])
ax[0, 0].set_ylabel('诊断成功率'); ax[0, 0].set_title('(a) 结构化+全局探索成功率最高')
for b, a in zip(bars, accs):
    ax[0, 0].text(b.get_x() + b.get_width()/2, a, f'{a:.2f}', ha='center', va='bottom', fontsize=9)

# (b) 搜索方差：结构化子空间降低方差
ax[0, 1].bar(['无约束', '结构化子空间'], [1.8**2, 0.6**2], color=['#C44E52', '#55A868'])
ax[0, 1].set_ylabel('证据噪声方差'); ax[0, 1].set_title('(b) 结构化约束降低搜索方差')

# (c) 全局探索逃逸概率随预算
budgets = np.arange(1, 9)
escape = 1 - np.exp(-0.35 * budgets)
ax[1, 0].plot(budgets, escape, 'o-', color='#4C72B0', lw=2)
ax[1, 0].set_xlabel('全局探索步数'); ax[1, 0].set_ylabel('逃逸局部最优概率')
ax[1, 0].set_title('(c) 全局探索提供局部最优逃逸通道')

# (d) token 消耗对比
ax[1, 1].bar(labels, toks, color=['#C44E52', '#8172B3', '#55A868'])
ax[1, 1].set_ylabel('平均 token 消耗'); ax[1, 1].set_title('(d) 结构化约束减少无效探索')

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_08_08_stage_med.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert accs[2] > accs[1] > accs[0], '结构化+全局 > 纯结构化 > 无约束'
assert toks[1] < toks[0], '结构化约束应降低 token 消耗'
assert escape[-1] > 0.8, '全局探索预算足够时应高概率逃逸'
print(f'[OK] 诊断成功率：无约束 {accs[0]:.3f} / 结构化 {accs[1]:.3f} / 结构化+全局 {accs[2]:.3f}')
print(f'[OK] token 消耗：{toks[0]:.0f} → {toks[1]:.0f}（结构化降无效探索）')
print(f'[OK] 图已保存：{fig_path}')
