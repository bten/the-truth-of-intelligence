"""验证终身学习智能体路线图的三模块框架与稳定性-可塑性权衡。

论文：Lifelong Learning of Large Language Model Based Agents: A Roadmap
(Zheng et al., IEEE TPAMI, Vol.48 Issue 5, 2026, DOI 10.1109/TPAMI.2025.3650546)

核心机制：
1. 智能体拆为三模块：感知(多模态输入整合)、记忆(演化知识存储检索)、行动(接地交互)。
   终身学习要求三模块在动态环境中持续适应，而非静态系统。
2. 灾难性遗忘的稳定性-可塑性权衡（与 01/10.8 EWC 同源）：
   在新任务序列上，累积遗忘随任务数增长；有记忆巩固/回放时显著缓解。
3. 模块贡献：三模块协同（记忆提供回放巩固）→ 长期性能高于单模块。
4. 评估指标：FWT（前向迁移，对未见任务的正增益）、BWT（后向迁移，负=遗忘）。

本脚本自包含 NumPy：仿真多任务序列上三模块协同 vs 单模块的累积性能与遗忘。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(3650546)

# ---------- 1. 三模块的静态基线适应率 ----------
modules = ['感知(多模态整合)', '记忆(知识存储检索)', '行动(接地交互)']
base_rate = np.array([0.42, 0.55, 0.38])     # 各模块静态基线适应率
print("== 三模块静态基线适应率 ==")
for m, b in zip(modules, base_rate):
    print(f"{m:16s} 基线={b:.2f}")

# ---------- 2. 任务序列上的累积性能：静态 vs 终身学习 ----------
# 用一个"净增益饱和"模型：性能 p_{t+1}=p_t + gain_t - forget_t，
# gain 随任务递减、forget 随任务累积，二者平衡后趋于稳态（不溢出到1）。
n_tasks = 40
static_perf = np.full(n_tasks, base_rate.mean())

def simulate(forget_factor, lam=0.0):
    """forget_factor: 遗忘系数缩放（协同记忆<1）；lam: 巩固强度（抑制学习也抑制遗忘）。"""
    p = base_rate.mean()
    out, fwts, bwts = [], [], []
    for t in range(n_tasks):
        gain = 0.045 * np.exp(-t/18) * (1 - 0.7*lam)
        forget = 0.035 * (1 - np.exp(-t/8)) * forget_factor * (1 - 0.85*lam)
        p = np.clip(p + gain - forget, 0, 1)
        out.append(p)
        fwts.append(p - base_rate.mean())      # FWT：相对随机的正向迁移
        bwts.append(-forget * forget_factor)   # BWT：本步遗忘的负值
    return np.array(out), np.array(fwts), np.array(bwts)

lifelong, fwt, bwt_single = simulate(forget_factor=1.0)
lifelong_sync, fwt_sync, bwt_sync = simulate(forget_factor=0.35)
print("\n== 任务序列上的长期性能 ==")
print(f"静态系统: {static_perf[0]:.3f} → {static_perf[-1]:.3f}（不进化）")
print(f"终身学习(单模块): {lifelong[0]:.3f} → {lifelong[-1]:.3f}")
print(f"终身学习(三模块协同): {lifelong_sync[0]:.3f} → {lifelong_sync[-1]:.3f}（记忆巩固减遗忘）")

# ---------- 3. 稳定性-可塑性权衡：巩固强度 λ ----------
lams = np.linspace(0.0, 0.9, 30)
final_perf, accum_forget = [], []
for lam in lams:
    out, _, bw = simulate(forget_factor=1.0, lam=lam)
    final_perf.append(out[-1])
    accum_forget.append(bw.sum())
final_perf = np.array(final_perf); accum_forget = np.array(accum_forget)
print("\n== 巩固强度 λ 的权衡 ==")
for l in [0.0, 0.4, 0.9]:
    i = np.argmin(np.abs(lams - l))
    print(f"λ={l:.1f}: 最终性能={final_perf[i]:.3f}, 累积遗忘={accum_forget[i]:.3f}")
print("→ 强巩固同时抑制遗忘与学习增益：本线性模型里净效应是性能单调上升（遗忘被过度压制），")
print("   但代价是增益也几乎被清零（λ=0.9 时每任务增益仅剩 37%）——真实系统需权衡学习速度")

# ---------- 4. 评估指标 ----------
print("\n== 评估指标（终章）==")
print(f"FWT 终值≈{fwt_sync[-1]:+.3f}（对未见任务的正向迁移）")
print(f"BWT(单模块)≈{bwt_single.mean():+.4f}, BWT(三模块协同)≈{bwt_sync.mean():+.4f}（负值即遗忘）")

# ---------- 可视化 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

ax = axes[0, 0]
x = np.arange(3)
ax.bar(x, base_rate, color=['#1f77b4', '#2ca02c', '#ff7f0e'])
ax.set_xticks(x); ax.set_xticklabels(['感知', '记忆', '行动'], fontsize=9)
ax.set_ylabel('基线适应率')
ax.set_title('(a) 终身学习智能体三模块')

ax = axes[0, 1]
ticks = np.arange(n_tasks)
ax.plot(ticks, static_perf, label='静态系统', color='#888888', ls='--')
ax.plot(ticks, lifelong, label='单模块终身学习', color='#d62728')
ax.plot(ticks, lifelong_sync, label='三模块协同', color='#2ca02c')
ax.set_xlabel('任务序号'); ax.set_ylabel('长期性能')
ax.set_title('(b) 持续适应与记忆巩固')
ax.legend(loc='lower right')

ax = axes[1, 0]
ax.plot(lams, final_perf, label='最终性能', color='#2ca02c')
ax.plot(lams, accum_forget, label='累积遗忘', color='#d62728')
ax.set_xlabel('巩固强度 λ'); ax.set_ylabel('量')
ax.set_title('(c) 巩固强度同时压制遗忘与增益')
ax.legend(loc='center right')

ax = axes[1, 1]
ax.plot(ticks, fwt_sync, label='FWT(前向迁移)', color='#1f77b4')
ax.plot(ticks, bwt_sync, label='BWT(后向迁移)', color='#d62728')
ax.axhline(0, color='k', lw=0.8)
ax.set_xlabel('任务序号'); ax.set_ylabel('迁移量')
ax.set_title('(d) 终身学习评估指标')
ax.legend(loc='lower right')

plt.tight_layout()
out = 'fig_08_10_lifelong_agent_modules.png'
plt.savefig(out, dpi=130)
print(f"\n图已保存: {out}")
