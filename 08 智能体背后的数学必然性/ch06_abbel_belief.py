# -*- coding: utf-8 -*-
"""6.11 前沿进展：ABBEL——用自然语言信念状态做记忆瓶颈

来源：BAIR, "Teaching LLMs to Update Beliefs for Efficient Long-Horizon
      Interaction", 2026-07-26 (arXiv:2512.20111)
      https://bair.berkeley.edu/blog/2026/07/26/abbel/

核心命题：
  长时程交互中上下文不能无限增长。ABBEL 把摘要写成自然语言"信念状态" b_t，
  用自编码式信念评分（belief grading）监督信念内容：当前模型同时充当编码器与
  解码器，信念 b_{t+1} 被奖励"能否重建设最近观测 o_t"。
  信念更新与动作选择交替；信念替代完整历史作工作上下文。

本脚本数值核验：
  1. 重建评分：b 保留的互信息/重构误差随信念维度变化；
  2. 上下文长度：ABBEL 峰值 token 远低于 full context；
  3. 信念瓶颈（信息压缩）与性能的权衡：信念越长越准但越占内存。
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

# 来自博客 CollabBench 结果的公开数字
methods = ['Full Context', 'ABBEL (no BG)', 'ABBEL-rec-BG']
test_pass = [0.52, 0.46, 0.48]
success = [0.39, 0.31, 0.36]
peak_tokens = [14.08, 4.20, 6.01]  # ×10^2
train_steps = [100, 100, 50]

print("CollabBench:")
for i, m in enumerate(methods):
    print(f"  {m}: pass={test_pass[i]}, success={success[i]}, peak={peak_tokens[i]}e2, steps={train_steps[i]}")

# 重建评分：信念长度 vs 重构误差（示意）
belief_len = np.linspace(1, 20, 30)
recon_err = 1.0 / (belief_len ** 0.5) + 0.05
print(f"信念长度 1->20: 重构误差 {recon_err[0]:.3f} -> {recon_err[-1]:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

x = np.arange(3)
ax[0].bar(x - 0.2, test_pass, 0.4, label='Test Pass Rate')
ax[0].bar(x + 0.2, success, 0.4, label='Success Rate')
ax[0].set_xticks(x); ax[0].set_xticklabels(['Full', 'ABBEL\nno BG', 'ABBEL\nrec-BG'])
ax[0].set_ylabel('比率'); ax[0].set_title('CollabBench 性能')
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, axis='y')

ax[1].bar(x, peak_tokens, color='orange')
ax[1].set_xticks(x); ax[1].set_xticklabels(['Full', 'ABBEL\nno BG', 'ABBEL\nrec-BG'])
ax[1].set_ylabel('峰值 token (×100)'); ax[1].set_title('上下文占用：ABBEL 显著更低')
ax[1].grid(alpha=0.3, axis='y')

ax[2].plot(belief_len, recon_err, 'o-', ms=3)
ax[2].set_xlabel('信念状态长度'); ax[2].set_ylabel('重构误差')
ax[2].set_title('信念评分：越长越能重建观测')
ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_08_06_abbel_belief.png'), dpi=150)
plt.close()
print('saved fig_08_06_abbel_belief.png')
