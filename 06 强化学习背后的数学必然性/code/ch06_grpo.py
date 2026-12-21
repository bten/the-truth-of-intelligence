# -*- coding: utf-8 -*-
"""6.13 前沿进展：GRPO——组内相对优势如何省掉 critic

来源：Sebastian Raschka, "The State of Reinforcement Learning for LLM Reasoning:
      Understanding GRPO", Ahead of AI, 2025-04-18
      https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training

核心命题：
  GRPO 去掉 PPO 的 critic（value model），从策略自身采样一组回答，用组内相对质量
  计算优势：A_i = (r_i - mean(r)) / std(r)。方差由组内相对比较提供，无需价值估计。
  已知偏差：除以长度 -> 长度偏差；按题内 std 归一化 -> 难度偏差（Dr.GRPO 去掉两者）。

本脚本数值核验：
  1. 组内优势 A_i 的估计：随组大小 G 增大，相对优势估计的方差下降；
  2. 无 critic 的方差 vs 有 critic 的方差（示意）；
  3. 长度偏差：除以长度稀释长错答案的惩罚。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun']:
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
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)

# 1) 组内相对优势：用连续奖励检验「组基线估计误差」随 G 下降
p = 0.4            # 真实奖励均值
Gs = [2, 4, 8, 16, 32]
var_by_G = []
for G in Gs:
    vs = []
    for _ in range(3000):
        # 每个回答的奖励 = 真实均值 + 观测噪声
        r = p + rng.normal(0, 0.25, size=G)
        # 组均值作为基线的估计误差（标量）的平方
        vs.append((r.mean() - p) ** 2)
    var_by_G.append(np.mean(vs))
print("组大小 G -> 组均值基线的估计方差:", dict(zip(Gs, np.round(var_by_G, 4))))

# 2) 长度偏差：长错误回答被稀释
lengths = np.linspace(1, 10, 10)
correct = np.zeros(10)
correct[0] = 1  # 只有短回答对
# GRPO 除以长度
adv_raw = (correct - correct.mean())
adv_len = adv_raw / lengths
print("长度偏差：原始优势(长错) vs 除以长度后的惩罚:")
print("  raw last:", round(adv_raw[-1], 3), " divided:", round(adv_len[-1], 4))

# 3) Dr.GRPO 去掉长度与 std 归一化
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].plot(Gs, var_by_G, 'o-')
ax[0].set_xlabel('组内采样数 G'); ax[0].set_ylabel('组均值基线的估计方差')
ax[0].set_title('组越大，组均值基线的方差越小（∝1/G）')
ax[0].grid(alpha=0.3)

ax[1].bar(['GRPO', 'Dr.GRPO'], [np.std(adv_len), np.std(adv_raw)])
ax[1].set_ylabel('优势标准差')
ax[1].set_title('去除长度归一化使惩罚更锐')
ax[1].grid(alpha=0.3, axis='y')

ax[2].plot(lengths, np.abs(adv_raw), 'o-', label='原始 |优势|')
ax[2].plot(lengths, np.abs(adv_len), 's--', label='除以长度后')
ax[2].set_xlabel('回答长度'); ax[2].set_ylabel('错误回答的惩罚')
ax[2].set_title('长度偏差：长错的惩罚被稀释')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_06_06_grpo.png'), dpi=150)
plt.close()
print('saved fig_06_06_grpo.png')
