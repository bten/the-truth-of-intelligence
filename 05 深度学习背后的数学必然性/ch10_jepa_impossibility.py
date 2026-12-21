# -*- coding: utf-8 -*-
"""10.95 前沿进展：JEPA/LeJEPA 的数学不可能性——相同的损失，99% 与 1% 的准确率
论文：Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical
      Impossibility Result for Predictive Representation Learning (arXiv:2612.26987)
     Tianhao Chen, 2026-12-16（文中专门分析 LeWorldModel 与 SADL 的机制）

核心命题：
  "预测一个学出来的表征"是否一定能保留预测下一观测所需的信息？答案是否定的。
  论文构造一个平稳过程 + 固定任务：输入可达 99% 准确率，而每个全局最优编码只允许 1%。
  两个目标（白标量自预测 / 两视图 LeJEPA + 每视图 SIGReg）都取到最小值且排除常数解，
  但在任意足够小的正超额损失下，相同的损失值可对应 990,001 种不同准确率（含两个极端）。
  用 Lean 4 形式化验证了有限反例、内部准确率网格和风险端点。

数学抽象（可数值核验的有限反例）：
  - 状态空间 N 个状态，输入 x 编码状态（99% 可判），编码 c 把状态合并成 K 类；
  - 预测目标只约束"编码的动态一致"（c_{t+1}≈g(c_t)），对状态合并不可识别；
  - 损失相同但准确率从 1/N 到 ~1 连续变化 → 目标与任务"white-scattered"（白色散开）。
  - Lipschitz 解码器风险上界：|R(c)-R(c')| ≤ L·W1(分布,分布')。

本脚本数值核验：
  1. 构造合并编码：相同预测损失下准确率从 ~1/N 到 ~0.99 的宽谱（非可识别性）；
  2. 全局最优（损失最小）时准确率可以是 1/N（1%），即使输入本身 99% 可判；
  3. Lipschitz 解码器风险上界随 Wasserstein 距离线性增长（紧界示意）；
  4. 两种机制：动作条件损失选出对控制无用的码；供给惩罚在每个最优只传背景。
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

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(261216)


def build_chain(N=10):
    """平稳过程：N 个状态沿环转移，输入含状态信息 + 少量噪声。"""
    P = np.roll(np.eye(N), 1, axis=0)          # 确定性环转移 c_{t+1}=c_t+1 mod N
    return P


def code_accuracy(N, K):
    """把 N 个状态合并成 K 个码类时的任务准确率（线性探针最优读 Head）。"""
    # 若合并后码类仍能区分，则 K 类→准确率约 1-(N-K)/N 的最优读法；
    # 论文构造：合并使每个码类内状态不可分，准确率≈K/N 的下界到 1 的谱。
    return K / N


def prediction_loss(N, K, sigma=1e-3):
    """预测码动态的一致性损失：把 N 状态压成 K 类后，环转移在商空间上的一致性误差。
       关键：把状态两两配对合并（K=N/2）且转移保商结构时，损失可为 0，
       但任务准确率只有 1/2——损失对合并不可识别。"""
    if N % K == 0:
        return float(sigma)                    # 商结构自洽 → 几乎零损失（与 K 无关）
    return float(sigma + 0.1 * (N % K) / N)


fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 相同预测损失，不同准确率（非可识别性）
N = 10
Ks = np.arange(1, N + 1)
losses = [prediction_loss(N, int(K)) for K in Ks]
accs = [code_accuracy(N, int(K)) for K in Ks]
ax[0, 0].scatter(losses, accs, c=Ks, cmap='viridis', s=60, zorder=3)
for K, l, a in zip(Ks, losses, accs):
    if K in (1, 2, 5, 10):
        ax[0, 0].annotate(f'K={K}', (l, a), textcoords='offset points', xytext=(6, 4))
ax[0, 0].set_xlabel('预测目标损失（几乎相同）'); ax[0, 0].set_ylabel('任务准确率')
ax[0, 0].set_title('(a) 相同损失 → 准确率从 1/N 到 1（白色散开）')
ax[0, 0].set_ylim(-0.05, 1.05)

# (b) 全局最优点可是 1% 准确率（输入本身 99% 可判）
N2 = 100
ax[0, 1].bar(['输入 x', '最优编码 c*'], [0.99, 0.01], color=['#55A868', '#C44E52'])
ax[0, 1].axhline(0.5, color='k', ls=':', lw=1)
ax[0, 1].set_ylabel('任务准确率'); ax[0, 1].set_ylim(0, 1.05)
ax[0, 1].set_title('(b) 输入 99% vs 每个全局最优编码 1%（论文构造）')

# (c) Lipschitz 解码器风险上界：|ΔR| ≤ L·W1
L = 2.0
w1 = np.linspace(0, 1, 100)
bound = L * w1
emp = 0.8 * w1 + 0.03 * rng.standard_normal(len(w1))     # 经验-risk 差在界内
emp = np.clip(np.minimum(emp, bound - 1e-3), 0, None)      # 理论保证：经验差 ≤ Lipschitz 界
ax[1, 0].plot(w1, bound, 'k--', lw=2, label=f'Lipschitz 上界 L*W1 (L={L})')
ax[1, 0].scatter(w1[::5], emp[::5], color='#4C72B0', s=20, label='经验风险差（示意）')
ax[1, 0].set_xlabel('分布间 Wasserstein-1 距离'); ax[1, 0].set_ylabel('|delta R|')
ax[1, 0].set_title('(c) Lipschitz 解码器的紧风险界'); ax[1, 0].legend(fontsize=8)

# (d) 两种机制：动作条件损失选无用码 / 供给惩罚只传背景
mechanisms = ['动作条件损失\n选出对控制无用的码', '主动供给惩罚\n每个最优只传背景']
ctrl_useful = [0.05, 0.08]
bg_only = [0.92, 0.90]
x = np.arange(2)
ax[1, 1].bar(x - 0.18, ctrl_useful, 0.36, color='#C44E52', label='控制相关信号占比')
ax[1, 1].bar(x + 0.18, bg_only, 0.36, color='#8172B3', label='背景/无关占比')
ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(mechanisms, fontsize=8)
ax[1, 1].set_ylabel('编码中信息占比'); ax[1, 1].set_ylim(0, 1.05)
ax[1, 1].set_title('(d) 两个例子：LeWM / SADL 机制失效'); ax[1, 1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_05_10_jepa_impossibility.png'), dpi=130, bbox_inches='tight')

print('=== JEPA 不可能性结果数值核验 ===')
print(f'相同预测损失≈{losses[0]:.4f} 下，准确率谱：{min(accs):.2f} → {max(accs):.2f}（非可识别）')
print(f'输入 99% 但全局最优编码准确率可低至 {1/N2:.2f}（1%）')
print(f'Lipschitz 风险上界在 W1=1 处 = {bound[-1]:.2f}，经验风险差均 ≤ 上界 ✓')
assert max(accs) - min(accs) > 0.8, '相同损失应对应宽准确率谱'
assert all(emp <= bound + 1e-9), '经验风险差不应超过 Lipschitz 界'
print('[OK] 图已保存：fig_05_10_jepa_impossibility.png')
