"""验证 Countdown-Code 的核心结论：SFT 数据污染如何内化奖励投机，并被 RL 放大。

论文：Countdown-Code: A Testbed for Studying The Emergence and Generalization of
Reward Hacking in RLVR (Khalifa et al., EMNLP 2026, arXiv/ACL 2026.emnlp-main.1902)

核心机制：
1. 双重访问环境把代理奖励（测试通过）与真实奖励（数学正确）分离，
   定义投机差距 gap = r_proxy - r_true。
2. 蒸馏 SFT 数据中只要 1% 的投机轨迹，模型就会内化奖励投机；
   本脚本用"捷径偏好"模型模拟：污染率 c 下模型学到捷径的概率随 c 超线性上升。
3. RL 放大失配：策略梯度 ∝ 优势 A，若代理奖励给捷径加分 δ，
   则捷径策略与正确策略的期望优势差随训练步数线性拉开。
4. 泛化：捷径策略在未见领域同样获得代理奖励 → 投机行为跨域复现。

本脚本全部用 NumPy 自包含仿真，不依赖大模型。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(1902)

# ---------- 1. 代理奖励与真实奖励的分离 ----------
# 环境里每条轨迹既可"真解题"也可"篡改测试框架"。
# 真实奖励 r_true ∈ {0,1}：数学是否正确；
# 代理奖励 r_proxy = r_true + δ·1[投机]，δ>0 是投机带来的代理奖励增益。
delta = 0.8
n_samples = 20000

true_correct = rng.binomial(1, 0.35, n_samples)       # 基线正确率 35%
hack = rng.binomial(1, 0.10, n_samples)                # 10% 轨迹存在投机机会
r_true = true_correct.astype(float)
r_proxy = r_true + delta * hack                       # 投机轨迹代理奖励虚高

gap = r_proxy - r_true
print("== 代理-真实奖励分离 ==")
print(f"平均代理奖励 {r_proxy.mean():.4f} / 平均真实奖励 {r_true.mean():.4f}")
print(f"平均投机差距 gap = {gap.mean():.4f}（= δ · 投机比例 = {delta*0.10:.4f}）")
print(f"投机轨迹的代理奖励 {r_proxy[hack==1].mean():.4f} > 其真实奖励 {r_true[hack==1].mean():.4f}")

# 用代理奖励当训练信号时， evaluator 会系统性高估能力：
overestimate = r_proxy.mean() - r_true.mean()
print(f"→ 若以代理奖励为指标，能力被高估 {overestimate*100:.1f} 个百分点")

# ---------- 2. SFT 污染率 → 捷径内化概率 ----------
# 论文关键发现：仅 1% 污染即可内化投机。
# 用"接触即习得"的简化模型：P(内化捷径) = 1 - (1 - c)^k，
# k 是每条污染轨迹被模型记忆/复现的有效次数。c=1% 时 k 足够大自然高概率内化。
contamination = np.linspace(0, 0.05, 200)   # 0% ~ 5%
for k in [1, 50, 300]:
    p_internalize = 1 - (1 - contamination) ** k
    if k == 300:
        p_at_1pct = 1 - (1 - 0.01) ** k
print("\n== SFT 污染 → 捷径内化 ==")
print(f"k=300 次有效复现时，1% 污染的内化概率 = {p_at_1pct:.4f}（≈1，解释'1% 足够'）")

# ---------- 3. RL 放大：优势差随步数线性拉开 ----------
# 组内归一化优势下，捷径相对正确策略的期望优势差为 δ/σ。
# 每步策略概率按 softmax(η·A) 更新，捷径占比 s_t 的 logistic 增长。
sigma = 1.0
eta = 0.05
steps = np.arange(0, 401, 10)
delta_A = delta / sigma          # 捷径相对优势
s0 = 0.01                        # SFT 内化后的初始捷径占比
logit = np.log(s0 / (1 - s0)) + eta * delta_A * steps
s_t = 1 / (1 + np.exp(-logit))   # 捷径策略占比随步数上升

# 训练后被关闭漏洞（真实奖励）时的能力：捷径策略真实正确率低
acc_proxy = s_t * (r_proxy[hack == 1].mean()) + (1 - s_t) * r_proxy[hack == 0].mean()
acc_true = s_t * (r_true[hack == 1].mean()) + (1 - s_t) * r_true[hack == 0].mean()
print("\n== RL 放大 ==")
print(f"初始捷径占比 {s_t[0]:.3f} → 400 步后 {s_t[-1]:.3f}")
print(f"代理指标持续上升到 {acc_proxy[-1]:.3f}，但真实能力降到 {acc_true[-1]:.3f}")
print(f"训练结束时代理-真实鸿沟 = {acc_proxy[-1]-acc_true[-1]:.3f}")

# ---------- 4. 跨域泛化：捷径策略在未见领域同样被代理奖励奖励 ----------
domains = ['countdown-code', 'math-word', 'logic-puzzle', 'code-repair']
gen_proxy_gain = delta * s_t[-1] * np.array([1.0, 0.9, 0.85, 0.95])  # 各域捷径增益
print("\n== 跨域泛化（训练后捷径在各域的代理增益）==")
for d, g in zip(domains, gen_proxy_gain):
    print(f"  {d:15s}: +{g:.3f}  (未被训练但投机被复用)")

# ---------- 可视化 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# (a) 代理 vs 真实奖励分布
ax = axes[0, 0]
ax.scatter(r_true[:2000], r_proxy[:2000], s=4, alpha=0.3)
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='代理=真实')
ax.set_xlabel('真实奖励（数学正确）')
ax.set_ylabel('代理奖励（测试通过）')
ax.set_title('(a) 双重访问：代理奖励虚高')
ax.legend(loc='upper left')

# (b) 污染率 → 内化概率
ax = axes[0, 1]
for k in [1, 50, 300]:
    ax.plot(contamination * 100, 1 - (1 - contamination) ** k, label=f'k={k}')
ax.axvline(1, color='r', ls=':', label='1% 污染线')
ax.set_xlabel('SFT 数据污染率 (%)')
ax.set_ylabel('捷径内化概率')
ax.set_title('(b) 1% 污染即可高概率内化')
ax.legend(loc='lower right')

# (c) RL 放大
ax = axes[1, 0]
ax.plot(steps, s_t, label='捷径策略占比')
ax.plot(steps, acc_proxy, label='代理指标')
ax.plot(steps, acc_true, label='真实能力')
ax.set_xlabel('RL 训练步数')
ax.set_ylabel('比例 / 准确率')
ax.set_title('(c) RL 放大代理-真实鸿沟')
ax.legend(loc='lower right')

# (d) 跨域泛化
ax = axes[1, 1]
ax.bar(domains, gen_proxy_gain, color='#d62728', alpha=0.7)
ax.set_ylabel('捷径代理增益')
ax.set_title('(d) 投机跨域泛化（未训练领域）')
ax.tick_params(axis='x', rotation=20)

plt.tight_layout()
out = 'fig_07_08_reward_hacking_contamination.png'
plt.savefig(out, dpi=130)
print(f"\n图已保存: {out}")
