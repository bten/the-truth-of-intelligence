"""验证后训练综述的核心结论：SFT/RL/测试时计算扩展的统一视角与推理时权衡。

论文：LLM Post-Training: A Deep Dive Into Reasoning Large Language Models
(Kumar et al., IEEE TPAMI, 2026, DOI 10.1109/TPAMI.2026.3720414, PMID 42550758)

核心机制：
1. 后训练三支柱：SFT（监督微调）、RL（强化学习）、Test-Time Scaling（测试时扩展）。
   预训练给通用基础，后训练定向塑造推理/对齐/专业能力。
2. 测试时计算扩展：把算力从训练阶段转移到推理阶段。
   性能随测试时计算量 C_test 对数增长：Acc ≈ Acc_∞ - a·C_test^{-α}（幂律饱和）。
   多条候选 + 验证器选择（best-of-N）是典型实现：N 条里选验证分数最高的。
3. best-of-N 的收益：随 N 对数增长（选对概率 1-(1-p)^N），但边际递减、成本线性增长。
4. 推理时权衡：算力预算固定时，训练 vs 测试的分配存在最优点。

本脚本自包含 NumPy：验证 best-of-N 的对数收益、幂律饱和与算力分配最优点。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(42550758)

# ---------- 1. best-of-N：选对概率随 N 增长 ----------
# 单条候选答对概率 p；best-of-N（有完美验证器）选对 = 1-(1-p)^N
p = 0.30
N = np.arange(1, 65)
p_correct = 1 - (1 - p) ** N
print("== best-of-N 的选对概率（p=0.30，完美验证器）==")
for n in [1, 4, 16, 32, 64]:
    i = np.argmin(np.abs(N - n))
    print(f"N={n:2d}: 选对概率={p_correct[i]:.3f}, 边际增益={p_correct[i]-p_correct[max(i-1,0)]:+.3f}")
print(f"→ N 从 1→64：概率 {p_correct[0]:.3f}→{p_correct[-1]:.3f}，边际递减")

# ---------- 2. 测试时计算的幂律饱和 ----------
# 计算量 C 增大时误差按幂律下降：err(C) = err_∞ + a·C^{-α}
C = np.logspace(0, 3, 100)
err_inf, a, alpha = 0.10, 0.45, 0.35
err = err_inf + a * C ** (-alpha)
acc = 1 - err
print("\n== 测试时计算扩展的幂律饱和 ==")
for c in [1, 10, 100, 1000]:
    i = np.argmin(np.abs(C - c))
    print(f"C={c:4d}: 准确率={acc[i]:.3f}, 误差={err[i]:.3f}（下界 {err_inf}）")
print("→ 计算翻 10× 准确率提升递减，逼近不可逾越的误差下界 err_∞")

# ---------- 3. 验证器不完美时的收益衰减 ----------
# 验证器有 q 的概率选对最佳候选：有效选对率被 q 折损
q_values = [1.0, 0.9, 0.7, 0.5]
print("\n== 验证器质量 q 对 best-of-N 的影响（N=16）==")
for q in q_values:
    # p_correct 中只有 q 比例能被正确识别，其余退化到随机 p
    effective = q * p_correct[15] + (1 - q) * p
    print(f"q={q:.1f}: 有效选对率={effective:.3f}")
print("→ 验证器是瓶颈资源：q 下降直接吃掉 best-of-N 的收益")

# ---------- 4. 训练 vs 测试算力分配最优 ----------
# 总算力 B 固定，分配 x 给训练、(1-x) 给测试。
# 训练提升基础能力 p_train(x)，测试用 best-of-N 放大。
B = 1.0
x = np.linspace(0.05, 0.95, 100)
p_train = 0.10 + 0.35 * (1 - np.exp(-4 * x))       # 训练提升饱和
N_eff = 1 + 8 * (1 - x)                             # 测试算力换候选数
final_acc = 1 - (1 - p_train) ** N_eff              # 组合效果
x_opt = x[np.argmax(final_acc)]
print("\n== 固定预算下的训练/测试算力分配 ==")
for xv in [0.2, 0.5, 0.8]:
    i = np.argmin(np.abs(x - xv))
    print(f"训练占比={xv:.1f}: 最终准确率={final_acc[i]:.3f}")
print(f"→ 最优训练占比 x*≈{x_opt:.2f}（过度偏向任一端都非最优）")

# ---------- 可视化 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

ax = axes[0, 0]
ax.plot(N, p_correct, color='#2ca02c')
ax.axhline(1, color='k', ls=':', label='上限1')
ax.set_xlabel('候选数 N'); ax.set_ylabel('best-of-N 选对概率')
ax.set_title('(a) 测试时采样：对数收益、边际递减')
ax.legend(loc='lower right')

ax = axes[0, 1]
ax.plot(C, acc, color='#1f77b4')
ax.axhline(1 - err_inf, color='r', ls=':', label=f'误差下界→上限 {1-err_inf:.2f}')
ax.set_xscale('log'); ax.set_xlabel('测试时计算量 C')
ax.set_ylabel('准确率'); ax.set_title('(b) 幂律饱和 $Acc=1-err_\\infty-aC^{-\\alpha}$')
ax.legend(loc='lower right')

ax = axes[1, 0]
q_arr = np.linspace(0.1, 1.0, 50)
eff = q_arr * p_correct[15] + (1 - q_arr) * p
ax.plot(q_arr, eff, color='#d62728')
ax.set_xlabel('验证器质量 q'); ax.set_ylabel('N=16 有效选对率')
ax.set_title('(c) 验证器质量决定测试时收益')
ax.set_ylim(p, 1)

ax = axes[1, 1]
ax.plot(x, final_acc, color='#ff7f0e')
ax.axvline(x_opt, color='k', ls=':', label=f'x*≈{x_opt:.2f}')
ax.set_xlabel('训练算力占比 x'); ax.set_ylabel('最终准确率')
ax.set_title('(d) 固定预算的最优算力分配')
ax.legend(loc='lower right')

plt.tight_layout()
out = 'fig_07_20_posttraining_testtime.png'
plt.savefig(out, dpi=130)
print(f"\n图已保存: {out}")
