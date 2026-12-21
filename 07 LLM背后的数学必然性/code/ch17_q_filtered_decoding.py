# -*- coding: utf-8 -*-
"""17.13 前沿进展：Q-Filtered Decoding——Neyman-Pearson 引理的解码实现
论文：Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths
      (arXiv:2612.11172)

核心命题：微调 LLM 提高成功率时，改动"本已成功"的生成是无益且有害的
(过度纠错)。QFD 把 token 级干预形式化为假设检验：
  H0: 基础模型本次生成会成功
  Type-I 错误: 删掉本会成功的 token(不必要干预)
  Power: 删掉本会失败的 token(必要干预)
由 Neyman-Pearson 引理，给定 Type-I 约束下最大化 Power 的最优检验，
是按 Q 值(选该 token 后继续用基础模型最终成功的概率)排序、删去 Q<c 者。
实现上用单个 d×d 矩阵 M 作用于末隐状态，经冻结 LM head + sigmoid
一次前向给全词表打分，仅增 <=0.25% 参数。

数学核心：
  Q(s,a) = P(最终成功 | 当前状态 s, 选 token a, 之后按基础模型)
  QFD: 保留 Q(s,a) >= c 的 token，重新归一化后采样
  NP 引理: 在 P(删成功token)<=α 下，按 Q 排序的阈值检验 Power 最大
  阈值 c 给出"保留成功生成不变"的概率下界。

脚本验证四件事：
  (a) 构造成功/失败两类 token 的 Q 值分布；
  (b) NP 阈值检验 vs 随机删除 vs 按词频删除：同 Type-I 下 Power 最高；
  (c) 阈值 c 提高 → 保留成功生成比例上升、成功率增益下降(权衡曲线)；
  (d) 保留率与过度纠错负相关(论文经验规律)。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(11)

# ---------- 构造 token 的 Q 值：成功类偏高，失败类偏低 ----------
N = 2000                                   # 候选 token 数
# 真实"选了该 token 最终会成功"的标签 y∈{0,1}
y = rng.binomial(1, 0.45, N)
# Q 值：成功 token 的 Q 偏高(beta 分布)，失败 token 偏低
Q = np.where(y == 1,
             rng.beta(6, 2, N),            # 成功类 Q 集中在高值
             rng.beta(2, 6, N))            # 失败类 Q 集中在低值
Q = np.clip(Q, 1e-6, 1 - 1e-6)

# ---------- (a)(b) NP 阈值检验 vs 基线：ROC ----------
def roc(scores, labels):
    """按 scores 降序当正类，返回 (FPR=Type-I, TPR=Power)。"""
    order = np.argsort(-scores)
    lab_sorted = labels[order]
    tp = np.cumsum(lab_sorted == 1)
    fp = np.cumsum(lab_sorted == 0)
    tpr = tp / (labels == 1).sum()
    fpr = fp / (labels == 0).sum()
    return fpr, tpr

fpr_q, tpr_q = roc(Q, y)                   # Q 值排序(=删除低 Q，故这里反向)
# 删除低 Q 等价于"把 1-Q 当分数、正类=失败token"，Power=删失败，Type-I=删成功
fpr_np, tpr_np = roc(1 - Q, 1 - y)
# 基线1：随机删除 → ROC 对角线
fpr_rand = np.linspace(0, 1, 100); tpr_rand = fpr_rand
# 基线2：按一个与成功弱相关的噪声分数删除
noise_score = Q + rng.normal(0, 0.35, N)
fpr_noise, tpr_noise = roc(1 - noise_score, 1 - y)

def power_at(fpr, tpr, alpha=0.1):
    idx = np.searchsorted(fpr, alpha)
    return float(tpr[min(idx, len(tpr) - 1)])

pow_np = power_at(fpr_np, tpr_np)
pow_noise = power_at(fpr_noise, tpr_noise)
pow_rand = alpha_rand = 0.10

# ---------- (c) 阈值 c：干预强度—保留率 权衡 ----------
cs = np.linspace(0.1, 0.9, 40)
n_fail = int((y == 0).sum()); n_succ = int((y == 1).sum())
keep_success, gain = [], []                # 保留成功生成比例 / 必要干预覆盖率
for c in cs:
    removed_succ = int(((Q < c) & (y == 1)).sum())   # 不必要干预(误删成功)
    removed_fail = int(((Q < c) & (y == 0)).sum())   # 必要干预(删掉失败)
    keep_success.append(1 - removed_succ / n_succ)   # c 越高删越多 → 保留率越低
    gain.append(removed_fail / n_fail)               # c 越高 → 覆盖失败越全
keep_success = np.array(keep_success); gain = np.array(gain)

# ---------- (d) 匹配成功率增益下：QFD vs 噪声方法的误删成功比例 ----------
# 在 ROC 上取相同 TPR(=gain 目标)时的 FPR(=误删成功 token 比例)，QFD 应更低
target_tpr = 0.5
def fpr_at_tpr(fpr, tpr, t=0.5):
    idx = np.searchsorted(tpr, t)
    return float(fpr[min(idx, len(fpr) - 1)])
fpr_qfd = fpr_at_tpr(fpr_np, tpr_np, target_tpr)
fpr_noisy = fpr_at_tpr(fpr_noise, tpr_noise, target_tpr)

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].hist([Q[y == 1], Q[y == 0]], bins=30, density=True,
              color=['#2ca02c', '#d62728'], label=['成功 token', '失败 token'], alpha=.7)
ax[0, 0].set_xlabel('Q 值 (成功概率估计)'); ax[0, 0].set_ylabel('密度')
ax[0, 0].set_title('(a) Q 值分离成功/失败 token'); ax[0, 0].legend(); ax[0, 0].grid(alpha=.3)

ax[0, 1].plot(fpr_np, tpr_np, lw=2, color='#1f77b4', label=f'Q 阈值 (NP最优, Power={pow_np:.2f})')
ax[0, 1].plot(fpr_noise, tpr_noise, '--', lw=2, color='#ff7f0e', label=f'噪声分数 (Power={pow_noise:.2f})')
ax[0, 1].plot(fpr_rand, tpr_rand, ':', lw=2, color='#7f7f7f', label='随机删除')
ax[0, 1].set_xlabel('Type-I 错误率 (删成功 token 比例)'); ax[0, 1].set_ylabel('Power (删失败 token 比例)')
ax[0, 1].set_title('(b) NP 引理：Q 阈值同 Type-I 下 Power 最大'); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)

ax[1, 0].plot(cs, keep_success, lw=2, color='#2ca02c', label='保留成功生成比例')
ax[1, 0].plot(cs, gain, lw=2, color='#d62728', label='失败 token 覆盖率')
ax[1, 0].set_xlabel('阈值 c (干预强度)'); ax[1, 0].set_ylabel('比例')
ax[1, 0].set_title('(c) 权衡：删得越多，覆盖失败越全但保留率越低'); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3)

ax[1, 1].bar(['QFD (NP最优)', '噪声分数'], [fpr_qfd, fpr_noisy], color=['#2ca02c', '#ff7f0e'], alpha=.85)
ax[1, 1].set_ylabel(f'误删成功 token 比例 (Power={target_tpr})')
ax[1, 1].set_title(f'(d) 同增益下 QFD 误删更少 ({fpr_qfd:.2f} vs {fpr_noisy:.2f})')
ax[1, 1].grid(alpha=.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_17_q_filtered_decoding.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert pow_np > pow_noise + 0.05, 'NP(Q值)检验 Power 应显著高于噪声分数'
assert pow_np > pow_rand + 0.2, 'NP 检验 Power 应显著高于随机'
assert np.all(np.diff(keep_success) <= 1e-9), '阈值越高(删越多)保留成功生成比例应单调不增'
assert np.all(np.diff(gain) >= -1e-9), '阈值越高失败覆盖率应单调不减'
assert fpr_qfd < fpr_noisy, '同 Power 下 QFD 误删成功 token 应更少'
print(f'[OK] NP Power={pow_np:.3f} > 噪声 {pow_noise:.3f} > 随机 {pow_rand:.3f}')
print(f'[OK] 阈值 c: 保留成功 {keep_success[0]:.2f}->{keep_success[-1]:.2f} (递减), 覆盖 {gain[0]:.2f}->{gain[-1]:.2f} (递增)')
print(f'[OK] 同 Power={target_tpr} 下误删成功: QFD {fpr_qfd:.3f} < 噪声 {fpr_noisy:.3f}')
