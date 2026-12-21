"""验证数据稀缺下 RL 的核心结论：数据效率、经验复用与采样复杂度。

论文：A Survey of Reinforcement Learning for Large Language Models under Data
Scarcity: Challenges and Solutions (Yu et al., ACL 2026, 2026.acl-long.1045)

核心机制（三层框架）：data-centric / training-centric / framework-centric。
1. 数据稀缺两面：外部监督有限 + 模型生成经验量受限 → 数据高效 RL 成为关键。
2. 经验复用：每条 rollout 被利用的次数 k 越多，单位监督信号的策略改进越大；
   但过度复用引入 off-policy 偏差（重要性比率漂移）。
3. 采样效率：达到目标性能所需样本数 N 与每样本信息量成反比；
   合成/增强数据提高信息覆盖 → 降低 N。
4. 验证器/奖励稀疏：可验证奖励(0/1) 是高价值监督，稀疏但无偏；
   对比稠密但含噪的奖励模型。

本脚本自包含 NumPy：仿真不同数据策略下的策略改进曲线与样本效率。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(1045)

# ---------- 1. 数据稀缺的两面 ----------
# 外部监督 S_ext 有限；模型自生成经验 S_gen 受算力限制；总量 S = S_ext + S_gen
S_ext = 200      # 高质量标注
S_gen_cap = 2000 # 生成经验上限
print("== 数据稀缺两面 ==")
print(f"外部监督 {S_ext} 条（稀缺），自生成经验上限 {S_gen_cap} 条（受算力限）")

# ---------- 2. 经验复用 k 与 off-policy 偏差 ----------
# 每条 rollout 复用 k 次：有效样本数↑ 但 importance ratio 方差↑
# 收益 ~ (1 - e^{-k/τ})；偏差惩罚 ~ k²·δ²（δ 是策略漂移）
reuse_k = np.arange(1, 12)
tau = 3.0
delta_drift = 0.06
gain = 1 - np.exp(-reuse_k / tau)
bias = delta_drift ** 2 * reuse_k ** 2
net = gain - bias
print("\n== 经验复用 k 的收益-偏差权衡 ==")
for k, g, b, n in zip(reuse_k, gain, bias, net):
    print(f"k={k:2d}: 复用收益={g:.3f}, 偏差惩罚={b:.3f}, 净={n:+.3f}")
k_opt = reuse_k[np.argmax(net)]
print(f"→ 最优复用次数 k*={k_opt}（GRPO 组内采样数正是这个旋钮）")

# ---------- 3. 样本效率：达到目标性能所需样本 N ----------
# 每样本信息量 I 越高（合成增强/覆盖好），N 越小：N ≈ log(1/ε)/I
info_quality = np.array([0.05, 0.10, 0.20, 0.40])  # 低质→高质数据
epsilon = 0.05
N_required = np.log(1/epsilon) / info_quality
strategies = ['原始稀疏', '去重清洗', '合成增强', '可验证奖励+增强']
print("\n== 样本效率（达到 ε=0.05 误差所需样本）==")
for s, i, n in zip(strategies, info_quality, N_required):
    print(f"{s:16s} 信息量={i:.2f}, 所需样本 N≈{n:.0f}")
print(f"→ 高质数据把样本需求降低 {N_required[0]/N_required[-1]:.0f}×")

# ---------- 4. 可验证奖励(稀疏无偏) vs 奖励模型(稠密含噪) ----------
# 两者都收敛，但可验证奖励无偏（收敛到真值），RM 有偏差地板
steps = np.arange(1, 201)
r_verifiable = 1 - np.exp(-steps / 40)                      # 无偏，收敛到 1
rm_bias = 0.12
r_rm = (1 - np.exp(-steps / 25)) - rm_bias * (1 - np.exp(-steps / 60))  # 稠密快但偏差地板
print("\n== 可验证奖励 vs 奖励模型 ==")
print(f"可验证奖励终值={r_verifiable[-1]:.3f}（无偏）")
print(f"奖励模型终值={r_rm[-1]:.3f}（含偏差地板 {rm_bias}）")
print("→ RLVR 用程序化验证器换掉含噪奖励模型，代价是仅适用于可验证任务")

# ---------- 可视化 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

ax = axes[0, 0]
ax.plot(reuse_k, gain, label='复用收益', color='#2ca02c')
ax.plot(reuse_k, bias, label='偏差惩罚', color='#d62728')
ax.plot(reuse_k, net, label='净收益', color='#1f77b4', lw=2)
ax.axvline(k_opt, color='k', ls=':', label=f'k*={k_opt}')
ax.set_xlabel('每条经验复用次数 k'); ax.set_ylabel('量')
ax.set_title('(a) 经验复用的收益-偏差权衡')
ax.legend(loc='lower right')

ax = axes[0, 1]
ax.bar(strategies, N_required, color=['#d62728', '#ff7f0e', '#1f77b4', '#2ca02c'])
ax.set_ylabel(f'达到 ε={epsilon} 所需样本数')
ax.set_title('(b) 数据质量决定样本效率')
ax.tick_params(axis='x', rotation=12)

ax = axes[1, 0]
ax.plot(steps, r_verifiable, label='可验证奖励(无偏)', color='#2ca02c')
ax.plot(steps, r_rm, label='奖励模型(稠密含噪)', color='#d62728')
ax.axhline(1 - rm_bias, color='#d62728', ls=':', label=f'RM 偏差地板 {rm_bias}')
ax.set_xlabel('训练步数'); ax.set_ylabel('真实性能')
ax.set_title('(c) RLVR vs 奖励模型')
ax.legend(loc='lower right')

ax = axes[1, 1]
# 数据稀缺下：监督量 S 对最终性能的边际收益递减
S = np.arange(50, 2100, 50)
perf = 0.5 + 0.4 * (1 - np.exp(-S / 400))
ax.plot(S, perf, color='#1f77b4')
ax.axvline(S_ext, color='r', ls=':', label=f'外部监督 {S_ext}')
ax.set_xlabel('监督信号总量 S'); ax.set_ylabel('最终性能')
ax.set_title('(d) 监督量的边际收益递减')
ax.legend(loc='lower right')

plt.tight_layout()
out = 'fig_06_05_data_scarcity_rl.png'
plt.savefig(out, dpi=130)
print(f"\n图已保存: {out}")
