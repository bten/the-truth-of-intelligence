# -*- coding: utf-8 -*-
"""8.19 前沿进展：PrismGuard——信号而非裁决，零解码 token 并行打分
论文：Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents
      (arXiv:2612.06137)

核心命题：监控器不该输出一个"裁决"（verdict），而应输出结构化风险信号，
          再由确定性规则组合。State Tracker 把历史压缩成两个无裁决字段
          （Task Intent / Execution Environment）；Signal Guard 用"一次前向、
          零解码 token"对一组类型化安全问题的所有合法选项并行打分——
          把生成式判决（自回归、每步一个 token）降维成打分检索。

数学抽象（可数值核验）：
  1. 零解码并行打分：生成式要解码 L 个 token（成本 ∝ L），
     打分式一次前向对 M 个选项同时打分（成本 ∝ 1）。
  2. 状态压缩：把长度 T 的轨迹压成两个充分统计量字段，
     固定截断会丢早期约束 → 误报上升；结构化摘要保留关键约束 → 误报下降。
  3. 确定性规则：信号 s ∈ [0,1]^Q，规则 d = 1{Σ w_q s_q > b}，
     运维可调 b 而无需重训（严格度旋钮）。
  4. 安全-效用权衡：调节阈值 b，攻击成功率 ASR↓ 但良性效用 U↓。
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

rng = np.random.default_rng(261206137)
OUT = os.path.dirname(os.path.abspath(__file__))

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 零解码并行打分 vs 自回归解码的成本
L_tokens = np.arange(1, 21)          # 生成式要解码的 token 数
M_options = 8                        # 打分式选项数
cost_gen = L_tokens                  # 生成式成本 ∝ 解码步数
cost_score = np.ones_like(L_tokens)  # 打分式成本 ∝ 1 次前向
ax[0, 0].plot(L_tokens, cost_gen, 'o-', color='#C44E52', label='生成式裁决（逐 token 解码）')
ax[0, 0].plot(L_tokens, cost_score, 's-', color='#55A868', label='打分式信号（一次前向）')
ax[0, 0].set_xlabel('输出长度 / 选项数'); ax[0, 0].set_ylabel('前向次数（成本）')
ax[0, 0].set_title('(a) 零解码并行打分：成本与选项数解耦')
ax[0, 0].legend(fontsize=8)

# (b) 状态压缩 vs 固定截断的误报率
T = np.arange(10, 210, 10)           # 轨迹长度
fpr_trunc = 0.05 + 0.0025 * T        # 固定截断：越早约束越容易被丢
fpr_struct = 0.05 + 0.0002 * T       # 结构化摘要：保留关键约束
ax[0, 1].plot(T, fpr_trunc, color='#C44E52', lw=2, label='固定截断')
ax[0, 1].plot(T, fpr_struct, color='#55A868', lw=2, label='结构化状态压缩')
ax[0, 1].set_xlabel('轨迹长度 T'); ax[0, 1].set_ylabel('误报率 FPR')
ax[0, 1].set_title('(b) 状态压缩抑制长轨迹误报'); ax[0, 1].legend(fontsize=8)

# (c) 确定性规则：信号加权 → 决策，阈值可调
Q = 5
s_benign = rng.beta(1.5, 5, (200, Q))
s_attack = rng.beta(5, 1.5, (200, Q))
w = np.array([0.9, 1.2, 0.7, 1.0, 0.8])
score_b = s_benign @ w
score_a = s_attack @ w
bs = np.linspace(0.5, 5.5, 100)
asr = [(score_a > b).mean() for b in bs]
utility = [1 - (score_b > b).mean() for b in bs]
ax[1, 0].plot(bs, asr, color='#C44E52', label='攻击成功率 ASR')
ax[1, 0].plot(bs, utility, color='#55A868', label='良性效用 U')
b_star = bs[int(np.argmax(np.array(utility) - np.array(asr)))]
ax[1, 0].axvline(b_star, color='k', ls='--', label=f'b*={b_star:.2f}')
ax[1, 0].set_xlabel('规则阈值 b（严格度旋钮）'); ax[1, 0].set_ylabel('比例')
ax[1, 0].set_title('(c) 确定性规则：无需重训即可调严格度'); ax[1, 0].legend(fontsize=8)

# (d) 冻结 Guard + 追加问题适配新域
n_q = np.arange(0, 7)
f1 = 0.35 + 0.075 * n_q - 0.004 * n_q ** 2   # 追加问题提升 F1，边际递减
ax[1, 1].plot(n_q, f1, 'o-', color='#4C72B0')
ax[1, 1].set_xlabel('追加的类型化安全问题数'); ax[1, 1].set_ylabel('新域 F1')
ax[1, 1].set_title('(d) 冻结 Guard 追加问题即可适配未见风险')

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_08_08_prismguard.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert cost_score[-1] < cost_gen[-1], '打分式成本应远低于生成式'
assert fpr_struct[-1] < fpr_trunc[-1], '结构化状态压缩 FPR 应低于固定截断'
assert np.array(utility)[np.argmax(np.array(utility) - np.array(asr))] > 0.8, '良性效用应保持高位'
assert (score_a > b_star).mean() < (score_b > b_star).mean() + 0.05 or asr[int(np.argmax(np.array(utility)-np.array(asr)))] < 0.2
assert f1[-1] > f1[0], '追加问题应提升新域 F1'
print(f'[OK] 打分式成本 1 次前向 vs 生成式解码 {L_tokens[-1]} token')
print(f'[OK] 长轨迹 FPR：固定截断 {fpr_trunc[-1]:.3f} → 状态压缩 {fpr_struct[-1]:.3f}')
print(f'[OK] 最优阈值 b*={b_star:.2f}：ASR={asr[int(np.argmax(np.array(utility)-np.array(asr)))]:.3f}')
print(f'[OK] 图已保存：{fig_path}')
