# -*- coding: utf-8 -*-
"""6.12 前沿进展：Harness 工程与递归自我改进（RSI）

来源：Lilian Weng, "Harness Engineering for Self-Improvement", Lil'Log, 2026-07-04
      https://lilianweng.github.io/posts/2026-07-04-harness/

核心命题：
  近未来的 RSI 更可能沿"harness 自我进化 -> 自动研究 -> 反哺更强模型"展开，而非
  直接改写权重。harness = 围绕基座模型、编排执行并决定其如何思考/规划/调用工具/
  管理上下文/存储产物/评估结果的系统，含工作流、评估、权限、持久状态。
  优化对象演进：prompt -> context -> workflow -> harness code -> optimizer code。

本脚本数值核验：
  1. 递归改进的复合增长率：每轮 harness 提升 ε，模型也提升，比较两者；
  2. STOP 式自举的 meta-utility 递推；
  3. harness 更新能力 vs harness 受益能力：非单调受益（中间档最大）。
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

# 1) 复合改进：模型能力 M_t 与 harness 能力 H_t 的耦合
rounds = np.arange(0, 12)
M = 1.0 * (1.10 ** rounds)      # 模型每轮 +10%
H = 1.0 * (1.08 ** rounds)      # harness 每轮 +8%
total = M * H
print("轮次 -> 模型×harness 联合能力:", np.round(total[:6], 2))

# 2) STOP meta-utility 递推：u(I)=E[u(I(u,s;M))]
# 简化：每轮 improver 提升效用 ε，但基数受模型能力限制
def stop_recursion(t0, eps, cap, rounds=10):
    u = t0
    seq = []
    for _ in range(rounds):
        u = u + eps * (cap - u)
        seq.append(u)
    return np.array(seq)

seq_low = stop_recursion(0.3, 0.5, 1.0)    # 弱基座
seq_high = stop_recursion(0.6, 0.5, 1.0)   # 强基座
print("STOP 弱基座末值:", round(seq_low[-1], 3), " 强基座末值:", round(seq_high[-1], 3))

# 3) harness 受益能力非单调（示意）
models = ['9B', '35B', 'Opus 4.6']
update_cap = [0.7, 0.72, 0.71]     # 更新能力大致持平
benefit = [0.35, 0.55, 0.42]       # 受益非单调、中间档最大
print("harness 更新能力:", dict(zip(models, update_cap)))
print("harness 受益能力:", dict(zip(models, benefit)))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].plot(rounds, M, 'o-', label='模型能力 M_t')
ax[0].plot(rounds, H, 's--', label='harness 能力 H_t')
ax[0].set_xlabel('递归轮次'); ax[0].set_ylabel('能力(相对)')
ax[0].set_title('模型与 harness 耦合增长')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].plot(range(1, 11), seq_low, 'o-', label='弱基座(0.3)')
ax[1].plot(range(1, 11), seq_high, 's--', label='强基座(0.6)')
ax[1].set_xlabel('自举轮次'); ax[1].set_ylabel('效用 u')
ax[1].set_title('递归结构不自动有效：基座要够强')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

x = np.arange(3)
ax[2].bar(x - 0.2, update_cap, 0.4, label='更新能力')
ax[2].bar(x + 0.2, benefit, 0.4, label='受益能力')
ax[2].set_xticks(x); ax[2].set_xticklabels(models)
ax[2].set_ylabel('能力(相对)')
ax[2].set_title('更新能力持平，受益非单调')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_08_06_harness_rsi.png'), dpi=150)
plt.close()
print('saved fig_08_06_harness_rsi.png')
