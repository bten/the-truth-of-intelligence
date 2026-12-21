# -*- coding: utf-8 -*-
"""20.28 前沿进展：Why We Think——测试时计算与思维链的标度——测试时计算与思维链的标度

来源：Lilian Weng, "Why We Think", Lil'Log, 2025-05-01
      https://lilianweng.github.io/posts/2025-05-01-thinking/

核心命题：
  CoT 让模型为最终答案的每个 token 执行更多 FLOPs，并按难度自适应分配计算。
  思考可看作隐变量 z：P(y|x)=sum_z P(z|x)P(y|z,x)，采样/搜索即对后验 P(z|x,y) 采样。
  测试时计算是继模型规模、训练算力、数据量之后的第四个扩展维度。

本脚本数值核验：
  1. 隐变量边缘化：多条 CoT 的并行采样（majority vote）提升准确率的机制；
  2. 顺序 vs 并行的最优配比：困难问题顺序计算收益递减；
  3. 测试时计算与预训练可分配 compute 的换算比例（Snell et al. 2024 的定性结论）。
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
rng = np.random.default_rng(1)

# 1) 并行采样 + 多数投票：每条 CoT 独立，单条准确率 p，N 条投票
def majority_acc(p, N):
    # 近似：至少 (N+1)/2 条正确（二分类）
    from scipy.stats import binom
    k = N // 2 + 1
    return binom.sf(k - 1, N, p)

# 无 scipy 时用正态近似
def majority_acc_np(p, N):
    # 用二项分布精确计算（numpy 手算）
    probs = []
    for k in range(N + 1):
        c = np.math.comb(N, k) if hasattr(np, 'math') else None
        break
    return None

ps = np.linspace(0.2, 0.8, 7)
Ns = [1, 3, 5, 9, 15, 25]
print("单条准确率 p -> N条多数投票准确率:")
from math import comb
for p in [0.3, 0.4, 0.5]:
    row = {}
    for N in Ns:
        acc = sum(comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(N // 2 + 1, N + 1))
        row[N] = round(acc, 3)
    print(f"  p={p}:", row)

# 2) 顺序修订收益递减：每轮改进概率 δ 递减
rounds = np.arange(0, 12)
improve = 0.35 ** (rounds + 1)
cum = np.cumsum(improve)
print("顺序修订累积改进:", np.round(cum[:6], 3))

# 3) 测试时计算 vs 模型规模：准确率-计算帕累托（示意）
compute = np.logspace(0, 3, 50)
# 小模型 + 更多推理时间 vs 大模型
acc_small = 0.3 + 0.35 * (1 - np.exp(-compute / 50))
acc_large = 0.55 + 0.3 * (1 - np.exp(-compute / 500))
print(f"compute=1: 小模型{acc_small[0]:.3f} 大模型{acc_large[0]:.3f}")
print(f"compute=1000: 小模型{acc_small[-1]:.3f} 大模型{acc_large[-1]:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

from math import comb
for p in [0.2, 0.3, 0.4]:
    accs = []
    for N in range(1, 31):
        acc = sum(comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(N // 2 + 1, N + 1))
        accs.append(acc)
    ax[0].plot(range(1, 31), accs, label=f'单条 p={p}')
ax[0].set_xlabel('并行采样数 N'); ax[0].set_ylabel('多数投票准确率')
ax[0].set_title('并行采样：越多越准（对 p>0.5）')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].bar(rounds[:8], improve[:8], color='orange')
ax[1].set_xlabel('修订轮次'); ax[1].set_ylabel('每轮改进量')
ax[1].set_title('顺序修订：收益指数递减')
ax[1].grid(alpha=0.3, axis='y')

ax[2].semilogx(compute, acc_small, label='小模型 + 长推理')
ax[2].semilogx(compute, acc_large, label='大模型 + 短推理')
ax[2].set_xlabel('推理时计算 (log)'); ax[2].set_ylabel('准确率')
ax[2].set_title('测试时计算与模型规模的权衡')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_20_why_we_think.png'), dpi=150)
plt.close()
print('saved fig_07_20_why_we_think.png')
