# -*- coding: utf-8 -*-
"""
ch08_mlm_mae_mask_dropout.py

把 MLM / MAE 的 mask 看作 Dropout（https://spaces.ac.cn/archives/8770）

MLM：每个 token 以 p 的概率保留、以 1-p 的概率换成 [MASK]，
    f(..., x_i, ...) -> f(..., x_i·ε + m·(1-ε), ...),  ε ~ Bernoulli(p)

既然 mask 是 Dropout，那么"关掉 Dropout"做微调时，
输入应当换成训练分布的期望 E[x_i·ε + m·(1-ε)] = p·x_i + (1-p)·m，
而 BERT 微调时却直接用了原始 x_i —— 这就是预训练/微调不一致的来源。

按 BERT 的 15% 选词、80% 换 [MASK]、10% 保留、10% 随机替换，
期望输入为 0.865·x_i + 0.12·m + 0.015·Avg，于是苏剑林给出的修正是
    Emb[i] <- 0.85·Emb[i] + 0.15·(0.8·Emb[m] + 0.1·Emb[i] + 0.1·Avg)

MAE 则是把 [MASK] 从 encoder 移除，等价于把 Attention 矩阵对应列置零
再按行归一化：A -> Norm(A ⊙ M̃)，M̃ 以 p 的概率为全 1、否则第 i 列为 0。
由于 E[M̃_i] 的第 i 列为 p、其余为 1，连乘后是"全 p 矩阵"，
归一化把常数 p 消掉，因此 E[Norm(A⊙M̃)] = Norm(A) —— MAE 天然一致。

本脚本数值验证上述两个结论，并量化"未修正的 MLM"带来的系统性偏差。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(2021)

# ---------------------------------------------------------------
# 实验一：MLM 的期望输入 vs 微调时直接使用的原始 embedding
# ---------------------------------------------------------------
d, V = 16, 200
emb = rng.normal(0, 1.0, (V, d))
mask_emb = rng.normal(0, 1.0, d)
avg_emb = emb.mean(axis=0)

p_keep = 0.85 + 0.15 * 0.10          # 选中后 10% 保留
p_mask = 0.15 * 0.80                 # 选中后 80% 换 [MASK]
p_rand = 0.15 * 0.10                 # 选中后 10% 随机替换
expected_input = p_keep * emb + p_mask * mask_emb + p_rand * avg_emb

mismatch_raw = np.linalg.norm(expected_input - emb, axis=1) / np.linalg.norm(emb, axis=1)
mismatch_raw_mean = mismatch_raw.mean()

# 按博客给出的权重做修正
corrected = 0.85 * emb + 0.15 * (0.8 * mask_emb + 0.1 * emb + 0.1 * avg_emb)
mismatch_corr = np.linalg.norm(corrected - expected_input, axis=1) / np.linalg.norm(emb, axis=1)
mismatch_corr_mean = mismatch_corr.mean()

# ---------------------------------------------------------------
# 实验二：MAE 的 Attention mask 在期望意义下等于原 Attention
# ---------------------------------------------------------------
n = 12
keep_prob = 0.25                      # MAE 只保留 25% 的 token
logits = rng.normal(0, 1.0, (n, n))
A = np.exp(logits - logits.max(axis=1, keepdims=True))
A /= A.sum(axis=1, keepdims=True)


def mask_product(n, p, rng):
    """∏_i M̃_i：MAE 保留固定比例 p 的 token，未保留的列整列为 0。"""
    k = max(1, int(round(p * n)))
    keep = rng.choice(n, size=k, replace=False)
    prod = np.zeros((n, n))
    prod[:, keep] = 1.0
    return prod


def norm_rows(A):
    return A / A.sum(axis=1, keepdims=True)


# 单次 mask 的 Attention 与原始 A 的偏差
single_rel = np.mean([np.linalg.norm(norm_rows(A * mask_product(n, keep_prob, rng)) - A)
                      / np.linalg.norm(A) for _ in range(200)])

sample_sizes = [10, 30, 100, 300, 1000, 3000, 10000]
mae_err = []
mask_err = []
for N in sample_sizes:
    acc = np.zeros_like(A)
    for _ in range(N):
        acc += mask_product(n, keep_prob, rng)
    acc /= N
    mask_err.append(np.linalg.norm(acc - keep_prob * np.ones_like(A)) / np.linalg.norm(acc))
    mae_err.append(np.linalg.norm(norm_rows(A * acc) - A) / np.linalg.norm(A))

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

ax = axes[0]
labels = ['MLM 未修正\n(直接用 x_i)', 'MLM 按博客公式修正', 'MAE\n(期望意义)']
vals = [mismatch_raw_mean * 100, mismatch_corr_mean * 100, 0.0]
bars = ax.bar(labels, vals, color=['crimson', 'seagreen', 'royalblue'],
              width=0.55, edgecolor='k', linewidth=0.8)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, '%.2f%%' % v,
            ha='center', fontsize=11)
ax.set_ylabel('预训练期望输入与微调输入的相对偏差 (%)', fontsize=11)
ax.set_title('mask 当作 Dropout：不修正会留下 %.1f%% 的系统性偏移' % (mismatch_raw_mean * 100),
             fontsize=12)
ax.set_ylim(0, mismatch_raw_mean * 100 * 1.35)
ax.grid(True, axis='y', alpha=0.25)

ax = axes[1]
ax.loglog(sample_sizes, mae_err, 'o-', color='royalblue', lw=2.3, ms=7,
          label='$N$ 次 mask 乘积平均后，$\\mathrm{Norm}(A\\odot\\bar M)$ 与 A 的偏差')
ax.loglog(sample_sizes, mae_err[0] * np.sqrt(sample_sizes[0] / np.array(sample_sizes)),
          'k--', lw=1.4, label='参考斜率 $N^{-1/2}$')
ax.axhline(single_rel, color='crimson', ls=':', lw=2.0,
           label='单次 mask 的偏差（约 %.0f%%）' % (single_rel * 100))
ax.set_xlabel('平均所用的 mask 采样次数 $N$（对数轴）', fontsize=11)
ax.set_ylabel('相对偏差', fontsize=11)
ax.set_title('$E[\\prod_i\\tilde M_i]=pJ$：常数 $p$ 被行归一化消掉，偏差随 $N$ 消失',
             fontsize=12)
ax.grid(True, which='both', alpha=0.25)
ax.legend(fontsize=9.5)

plt.tight_layout()
plt.savefig('fig_05_08_05.png', dpi=150)

print('MLM 未修正的相对偏差        : %.2f%%' % (mismatch_raw_mean * 100))
print('MLM 修正后的残差            : %.2e' % mismatch_corr_mean)
print('MAE 单次 mask 的 Attention 偏差: %.1f%%' % (single_rel * 100))
print('MAE mask 平均 3000 次后的偏差 : %.2e' % mae_err[sample_sizes.index(3000)])
print('平均 mask 矩阵与 pJ 的偏差    : %.2e' % mask_err[sample_sizes.index(3000)])
