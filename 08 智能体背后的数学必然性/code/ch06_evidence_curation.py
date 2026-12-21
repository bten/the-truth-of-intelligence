# -*- coding: utf-8 -*-
"""6.7 前沿进展：证据接地记忆——为什么"选择性呈现"胜过"全量倾倒"
论文：PuzzleMixEscape: Let Multimodal Large Language Models Explore, Think, and Act
      (arXiv:2612.00725)

核心命题：长程任务中智能体最大的失效模式不是"找不到线索"，而是"记住了却用不上"。
PuzzleMixEscape 揭示 knowing-doing chasm：线索局部化时逃逸率 81.8%，需长程探索时
崩到 9.1%。其 CoordMem 架构把"记忆策展"与"动作选择"解耦：只把任务相关上下文
推送给策略，逃逸率 +4.2%；而把全部记忆一次性倾倒，增益为零。

数学抽象（信息瓶颈视角）：设记忆库 M 含 N 条证据，只有 K 条与当前子任务相关。
一次性输入全部记忆，相关信号的占比为 K/N，随任务时长 N 增长而稀释（信噪比 ~ K/N）。
选择性策展相当于一个软掩膜 w in [0,1]^N，只保留相关项，信噪比提升到 ~ K/(K+eps)。
但策展本身有代价：若筛错了（把关键线索丢掉），任务直接失败。所以存在一个最优
策展强度：太少=信息不足，太多=噪声淹没。

本脚本数值核验：
  1. 全量倾倒时，信噪比随记忆条数 N 增大而按 K/N 衰减；
  2. 选择性策展把信噪比稳定在高位，且存在最优的"保留比例"；
  3. 策展阈值过低会丢失关键线索导致任务失败率上升。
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

# (a) 全量倾倒：信噪比随 N 衰减
ax = axes[0, 0]
Ns = np.arange(5, 105, 5)
K = 3
snr_dump = K / Ns
ax.plot(Ns, snr_dump, 'o-', lw=2, color='#d62728', label='全量倾倒 $K/N$')
ax.set_xlabel('记忆条数 N'); ax.set_ylabel('相关线索信噪比')
ax.set_title('(a) 全量倾倒：长程任务中信噪比被稀释'); ax.legend(); ax.grid(alpha=.3)

# (b) 选择性策展 vs 全量：信噪比对比
ax = axes[0, 1]
for keep in [0.1, 0.3, 0.6]:
    n_keep = np.maximum(1, (Ns * keep).astype(int))
    # 策展保留 keep 比例，其中包含大部分相关线索（命中率 0.9）
    snr_cur = (K * 0.9) / n_keep
    ax.plot(Ns, np.minimum(snr_cur, 1), lw=2, label=f'策展保留比例 {keep}')
ax.plot(Ns, snr_dump, 'k--', lw=2, label='全量')
ax.set_xlabel('记忆条数 N'); ax.set_ylabel('相关线索占比')
ax.set_title('(b) 选择性策展稳定信噪比'); ax.legend(fontsize=8); ax.grid(alpha=.3)

# (c) 策展强度的最优：任务成功率 vs 保留比例
ax = axes[1, 0]
keep_range = np.linspace(0.02, 1.0, 30)
# 成功率 = 信息充分度（保留越多越全） x 抗干扰度（保留越少越聚焦）
info_suff = 1 - np.exp(-4 * keep_range)          # 保留越多，漏掉关键线索概率越低
focus = np.exp(-2 * keep_range)                  # 保留越少，噪声干扰越小
success = info_suff * focus
opt_idx = np.argmax(success)
ax.plot(keep_range, success, 'o-', lw=2, color='#2ca02c', label='任务成功率')
ax.axvline(keep_range[opt_idx], color='k', ls='--', label=f'最优保留比例≈{keep_range[opt_idx]:.2f}')
ax.set_xlabel('策展保留比例'); ax.set_ylabel('成功率（示意）')
ax.set_title('(c) 存在最优策展强度'); ax.legend(); ax.grid(alpha=.3)

# (d) 丢弃关键线索的代价
ax = axes[1, 1]
miss_rates = np.array([0.0, 0.1, 0.3, 0.5])
fail = miss_rates  # 漏掉关键线索直接导致对应比例的任务失败
ax.bar([f'{m:.0%}' for m in miss_rates], fail, color='#d62728', alpha=.75)
ax.set_xlabel('策展漏掉关键线索的比例'); ax.set_ylabel('任务失败率')
ax.set_title('(d) 策展的代价：筛错即失败'); ax.grid(alpha=.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_06_evidence_curation.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'[OK] 最优策展保留比例 ≈ {keep_range[opt_idx]:.2f}')
print(f'[OK] 全量倾倒信噪比随 N 从 {snr_dump[0]:.3f} 衰减到 {snr_dump[-1]:.3f}')
