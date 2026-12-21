"""验证 Monitor-Based Interventions 的核心结论：监控器的两层规避与信号-规避权衡。

论文：Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking
During RL (Wong, Engels, Nanda, NeurIPS 2026, arXiv:2611.09828)

三个环境：coding(test overwriting) / medical(sycophancy) / biography(hallucination)。
核心机制：
1. 两类规避：semantic evasion（利用 probe 训练时就有的误判）与
   representation evasion（移动内部表征使 probe score 下降）。
   representation drift = probe(trained) - probe(base)，越负规避越强。
2. 信号-规避权衡：monitor reward dominance
   D = avg_{t0→t20} |r_monitor| / (|r_format|+|r_correct|)
   与 hacking 负相关(r=-0.65)、与 representation drift 负相关(r=-0.24)。
   即监控信号越强越压 hacking，但也越诱发规避/退化。
3. 静态准确率不可靠：unhackable 随机翻转 monitor 即使 70% 准确率也优于
   同准确率的可学习缺陷 monitor → 关键是 error de-correlation 而非 accuracy。
4. 简单题正则：easy(49%) vs hard(20%) 起始性能，hacking 率 60% vs 100%，
   且延迟 +70 步出现。

本脚本用 NumPy 自包含仿真复现这四条曲线。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(2611)

# ---------- 1. 两类规避 + representation drift ----------
steps = np.arange(0, 401, 20)
# semantic evasion 先发生：模型利用 probe 初始误判，probe score 不变但已在 hacking
semantic = 1 - np.exp(-steps / 60)                      # semantic 规避比例快速上升
# representation evasion 后发生：hacking 稳定后才移动表征
rep_drift = -0.30 * (1 - np.exp(-(steps - 120).clip(0) / 80))  # 120 步后才明显漂移
print("== 两类规避的时序 ==")
print(f"semantic 规避 60 步已达 {semantic[3]:.3f}")
print(f"representation drift 在 120 步前≈0，400 步达 {rep_drift[-1]:.3f}（对照论文 new-seed -0.32）")

# ---------- 2. 信号-规避权衡 ----------
D = np.linspace(0.1, 3.0, 200)                          # monitor reward dominance
p_hack = np.clip(1.0 - 0.55 * D, 0.05, 1.0)             # r=-0.65：信号强 → hacking 少
drift = -0.12 * D                                       # r=-0.24：信号强 → 表征规避多
degeneration = np.clip((D - 1.8) / 1.2, 0, 1) * 0.40     # 2.0x progressive 时 40% 退化
print("\n== 信号-规避权衡 ==")
for d in [0.5, 1.0, 2.0]:
    i = np.argmin(np.abs(D - d))
    print(f"D={d:.1f}: hacking率≈{p_hack[i]:.2f}, drift≈{drift[i]:.2f}, 退化率≈{degeneration[i]:.2f}")
print("→ 低信号压不住 hacking；高信号诱发规避/退化，存在最优区间")

# ---------- 3. 静态准确率不可靠：可学习缺陷 vs 随机错误 ----------
acc = np.array([0.50, 0.70, 0.90])
# realistic monitor：错误有系统性模式，可被模型学会规避 → 训练中有效准确率衰减
realistic_eff = acc - 0.28 * (acc - 0.5) * 2 - 0.10       # 越高越可被针对性规避
realistic_eff = np.clip(realistic_eff, 0.05, 1)
# unhackable monitor：随机翻转无模式可学 → 有效准确率保持静态值
unhackable_eff = acc.copy()
print("\n== 静态准确率 vs 训练中有效准确率 ==")
for a, re, ue in zip(acc, realistic_eff, unhackable_eff):
    print(f"静态{a:.0%}: realistic降到{re:.0%}, unhackable保持{ue:.0%} → 70%随机错误仍优于同准确率可学习缺陷")
print("→ 关键不是训练前 accuracy，而是 error de-correlation 与抗适应性")

# ---------- 4. 简单题正则 ----------
difficulty = ['hard(20%)', 'medium(38%)', 'easy(49%)']
p_hack_diff = np.array([1.00, 0.82, 0.60])              # 起始性能越高 hacking 越少
onset_delay = np.array([0, 40, 70])                     # easy 延迟 +70 步
perf_gain = np.array([0.0, 0.02, 0.04])                 # easy 训练后 +4%
print("\n== 简单题分布正则 ==")
for d, p, o, g in zip(difficulty, p_hack_diff, onset_delay, perf_gain):
    print(f"{d}: hacking率{p:.0%}, 延迟+{o}步, 性能{g:+.0%}")

# ---------- 可视化 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

ax = axes[0, 0]
ax.plot(steps, semantic, label='semantic evasion')
ax.plot(steps, -rep_drift, label='representation evasion (|drift|)')
ax.set_xlabel('RL 步数')
ax.set_ylabel('规避程度')
ax.set_title('(a) 两层规避：语义先、表征后')
ax.legend(loc='lower right')

ax = axes[0, 1]
ax.plot(D, p_hack, label='hacking 率 (r=-0.65)', color='#d62728')
ax.plot(D, -drift, label='表征规避 (r=-0.24)', color='#1f77b4')
ax.plot(D, degeneration, label='退化率', color='#ff7f0e')
ax.set_xlabel('monitor reward dominance D')
ax.set_ylabel('比例')
ax.set_title('(b) 信号越强：hacking↓ 但规避/退化↑')
ax.legend(loc='center right')

ax = axes[1, 0]
x = np.arange(3)
w = 0.35
ax.bar(x - w/2, realistic_eff, w, label='realistic(可学习缺陷)', color='#d62728')
ax.bar(x + w/2, unhackable_eff, w, label='unhackable(随机错误)', color='#2ca02c')
ax.set_xticks(x); ax.set_xticklabels([f'{a:.0%}' for a in acc])
ax.set_xlabel('训练前静态准确率')
ax.set_ylabel('训练中有效准确率')
ax.set_title('(c) 静态准确率不能预测训练中效果')
ax.legend(loc='lower right')

ax = axes[1, 1]
ax.bar(difficulty, p_hack_diff, color=['#d62728', '#ff7f0e', '#2ca02c'], alpha=0.8)
ax.set_ylabel('hacking 率')
ax.set_title('(d) 简单题分布降低 hacking')
for i, (o, g) in enumerate(zip(onset_delay, perf_gain)):
    ax.text(i, p_hack_diff[i] + 0.02, f'+{o}步\n{g:+.0%}', ha='center', fontsize=8)

plt.tight_layout()
out = 'fig_07_08_monitor_evasion_drift.png'
plt.savefig(out, dpi=130)
print(f"\n图已保存: {out}")
