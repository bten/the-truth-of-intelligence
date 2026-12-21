# -*- coding: utf-8 -*-
"""17.16 前沿进展：长上下文问答的评估——忠实度与有用性正交

来源：Eugene Yan, "Evaluating Long-Context Question & Answer Systems", 2025
      https://eugeneyan.com/writing/qa-evals

核心命题：
  长上下文 QA 的两个正交维度：忠实度（严格依据文档、不幻觉）与有用性（相关、全面、
  简洁）。忠实度含"知道何时说不知道"；评估方法有 claim-based 断言验证、LLM-as-Judge、
  pairwise 比较，需校准 recall/precision。

本脚本数值核验：
  1. 证据位置效应：信息在文档开头/中部/结尾时召回差异（lost in the middle）；
  2. claim 级忠实度：被支持断言占比；
  3. 评估器校准：recall/precision 对判断质量的影响。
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

# 1) 证据位置：lost in the middle
pos = np.linspace(0, 1, 11)  # 0=开头, 1=结尾
# 典型 U 形曲线：两端高、中间低
acc = 0.9 - 0.35 * np.exp(-((pos - 0.5) ** 2) / 0.05)
print("位置 0->1: 准确率", np.round(acc[[0, 5, 10]], 3))

# 2) claim-level 忠实度：支持的断言 / 总断言
claims = [1, 1, 1, 0, 1, 0, 1, 1]  # 1=被文档支持
faith = np.mean(claims)
print(f"claim 忠实度 = {sum(claims)}/{len(claims)} = {faith:.3f}")

# 3) 评估器校准：recall/precision
tp = 8
fp = 2
fn = 3
rn = tp / (tp + fn)
prec = tp / (tp + fp)
print(f"评估器 recall={rn:.3f}, precision={prec:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].plot(pos, acc, 'o-')
ax[0].set_xlabel('证据位置（0=开头, 1=结尾）'); ax[0].set_ylabel('准确率')
ax[0].set_title('lost in the middle：中间证据易被忽略')
ax[0].grid(alpha=0.3)

ax[1].bar(['忠实度', '有用性'], [0.625, 0.8], color=['steelblue', 'orange'])
ax[1].set_ylim(0, 1); ax[1].set_ylabel('得分')
ax[1].set_title('两维度正交')
ax[1].grid(alpha=0.3, axis='y')

ax[2].bar(['recall', 'precision'], [rn, prec])
ax[2].set_ylim(0, 1); ax[2].set_ylabel('分数')
ax[2].set_title('LLM 评估器校准')
ax[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_17_long_context_qa_eval.png'), dpi=150)
plt.close()
print('saved fig_07_17_long_context_qa_eval.png')
