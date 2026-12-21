# -*- coding: utf-8 -*-
"""20.25 前沿进展：推理时扩展的类别学——七种方法的统一账本

来源：Sebastian Raschka, "Categories of Inference-Time Scaling for Improved LLM
      Reasoning", Ahead of AI, 2026-01-24
      https://magazine.sebastianraschka.com/p/categories-of-inference-time-scaling

核心命题：
  推理时扩展（training-free）可归为：CoT 提示、自洽、best-of-N 排序、拒绝采样+验证器、
  自精炼、解路径搜索。本质是在推理时花更多算力换质量，可看作"采样-验证-搜索"的谱系。

本脚本数值核验：
  1. 拒绝采样+验证器：N 采样取通过验证者，准确率随 N 与验证器精度变化；
  2. best-of-N：用 PRM 打分排序 vs 随机选；
  3. 自洽多数投票：p>0.5 时随 N 收敛到 1，p<0.5 时反降。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
from math import comb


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

# 1) 拒绝采样 + 验证器：至少一个正确且通过验证
# 单样本正确率 p，验证器对正确的通过率 tp，对错误的误报率 fp
def reject_accuracy(p, tp, fp, N):
    # 至少一个样本"被接受且正确"；若都不接受则退化为取第一个
    # 简化：每个样本正确且验证通过概率 p*tp；错误但被接受 p_fp=(1-p)*fp
    acc = 1 - (1 - p * tp) ** N
    return acc

Ns = [1, 2, 4, 8, 16, 32]
print("拒绝采样(验证器 tp=0.9,fp=0.1): p=0.3 ->", [round(reject_accuracy(0.3, 0.9, 0.1, N), 3) for N in Ns])

# 2) best-of-N：PRM 排序 vs 随机
def best_of_n(p, N, prm_quality=0.8):
    # 质量 q=0.8：PRM 以 0.8 概率把正确排在前面（简化但单调）
    return 1 - (1 - p) ** (1 + prm_quality * (N - 1)) if False else None

# 用蒙特卡洛模拟 best-of-N
def simulate_bon(p, N, prm_acc, trials=3000):
    good = 0
    for _ in range(trials):
        correct = (np.random.random(N) < p)
        if prm_acc == 0.5:  # 随机选
            pick = np.random.randint(N)
        else:
            score = correct * prm_acc + (1 - correct) * (1 - prm_acc) + np.random.random(N) * 0.02
            pick = np.argmax(score)
        good += correct[pick]
    return good / trials

rng = np.random.default_rng(0)
np.random.seed(0)
for prm in [0.5, 0.7, 0.9]:
    print(f"best-of-N (PRM={prm}): p=0.3 N=16 -> {simulate_bon(0.3, 16, prm, 1500):.3f}")

# 3) 自洽
for p in [0.4, 0.5, 0.6]:
    acc = [sum(comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(N // 2 + 1, N + 1)) if N > 0 else p for N in range(1, 25)]
    print(f"自洽 p={p}: N=1 {acc[0]:.3f} -> N=24 {acc[-1]:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

for p in [0.2, 0.4, 0.6]:
    accs = [sum(comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(N // 2 + 1, N + 1)) for N in range(1, 25)]
    ax[0].plot(range(1, 25), accs, label=f'p={p}')
ax[0].set_xlabel('采样数 N'); ax[0].set_ylabel('多数投票准确率')
ax[0].set_title('自洽：p>0.5 才随 N 上升')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

Ns2 = np.arange(1, 33)
for p in [0.2, 0.3, 0.4]:
    ax[1].plot(Ns2, [reject_accuracy(p, 0.9, 0.1, N) for N in Ns2], label=f'p={p}')
ax[1].set_xlabel('采样数 N'); ax[1].set_ylabel('拒绝采样准确率')
ax[1].set_title('拒绝采样+验证器')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

ax[2].bar(['随机选(N=16)', 'PRM=0.7', 'PRM=0.9'],
          [simulate_bon(0.3, 16, 0.5, 1500), simulate_bon(0.3, 16, 0.7, 1500), simulate_bon(0.3, 16, 0.9, 1500)])
ax[2].set_ylabel('准确率')
ax[2].set_title('best-of-N：验证器质量决定收益')
ax[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_20_inference_time_scaling.png'), dpi=150)
plt.close()
print('saved fig_07_20_inference_time_scaling.png')
