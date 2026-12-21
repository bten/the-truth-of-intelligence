# -*- coding: utf-8 -*-
"""6.10 前沿进展：智能体记忆的组件——梦境巩固、wiki 与检索的放大作用

来源：Anthropic, "The components of agent memory", 2026-11-06
      https://www.anthropic.com/research/components-of-agent-memory

核心命题：
  Agent memory = 跨会话保留、可读为上下文的知识（排除权重、in-context、compaction）。
  dreaming（离线巩固）对照原始 transcript 纠错、构建 wiki、上浮层级、填补空缺。
  关键判据：记忆是预测（写入即预测未来仍相关）；自主 salience 判断优于固定规则；
  注入层必须精简；search 是 wiki 的放大器。

本脚本数值核验：
  1. 注入层精简：MEMORY.md 仅前 200 行/25KB 作索引，命中率/召回；
  2. search + wiki 增益：随 wiki 增长，准确率 54%->61%，节省 ~20k token；
  3. "只记录失败"固定规则削弱增益：规则 vs 自主 salience 的对比（示意）。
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

# 1) 注入层索引：前 200 行 / 25KB
# 设总笔记文件大小，注入比例
total_kb = np.array([25, 100, 500, 2000])
inject_kb = np.minimum(25, total_kb)
print("注入比例:", np.round(inject_kb / total_kb, 3))

# 2) search + wiki 随 wiki 轮次增长
dreaming_rounds = np.arange(0, 129, 8)
# 示意：随 dreaming 增长，wiki 覆盖增益饱和
acc_wiki = 0.54 + 0.07 * (1 - np.exp(-dreaming_rounds / 40))
print(f"search+wiki: 轮次0 {acc_wiki[0]:.2f} -> 轮次128 {acc_wiki[-1]:.2f}")

# 3) 规则 vs 自主：只记录失败削弱
methods = ['自主 salience', '只记录失败']
gains = [1.0, 0.4]  # 归一化增益(示意)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].plot(total_kb, inject_kb / total_kb, 'o-')
ax[0].set_xscale('log')
ax[0].set_xlabel('记忆文件总大小 (KB)'); ax[0].set_ylabel('注入比例')
ax[0].set_title('注入层精简：只加载顶层 25KB')
ax[0].grid(alpha=0.3)

ax[1].plot(dreaming_rounds, acc_wiki, 'o-', ms=3, color='green')
ax[1].set_xlabel('dreaming 轮次'); ax[1].set_ylabel('准确率')
ax[1].set_title('search+wiki 随巩固轮次提升')
ax[1].grid(alpha=0.3)

ax[2].bar(methods, gains, color=['steelblue', 'salmon'])
ax[2].set_ylabel('记忆带来的增益(归一化)')
ax[2].set_title('自主 salience 优于固定规则')
ax[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_08_06_agent_memory_components.png'), dpi=150)
plt.close()
print('saved fig_08_06_agent_memory_components.png')
