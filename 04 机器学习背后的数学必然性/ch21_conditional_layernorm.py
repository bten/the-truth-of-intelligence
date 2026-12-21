# -*- coding: utf-8 -*-
"""
条件 LayerNorm：用一组 (gamma_c, beta_c) 在共享编码器上做多任务
  - 标准 LN 把激活拉到零均值、单位方差，再做逐维仿射：
        LN(h) = gamma * (h - mu) / sigma + beta
  - 条件 LN 让仿射参数随任务 c 变化：
        CLN(h; c) = gamma_c * (h - mu) / sigma + beta_c,
        gamma_c = 1 + g_c,  beta_c = b_c,  c 为 one-hot 任务 id,
        (g_c, b_c) 是条件矩阵 G, B ∈ R^{D×K} 的第 c 列，只多 2DK 个参数。
  - 等价形式：对归一化表示 z = (h - mu) / sigma，
        CLN(h; c) = diag(gamma_c) z + beta_c,
    即“任务专属的对角缩放 + 平移”。任务专属全连接层 W_c z + b_c 中，
    只有对角线（与本式重合）和偏置带任务信息，非对角项只是重复共享层的混合。

本脚本量化三件事：不同条件造成的表示差异、CLN 与对角仿射的等价误差、
以及相对任务专属 Adapter / 前馈层的参数增量。

参考：苏剑林《搜狐文本匹配：基于条件LayerNorm的多任务baseline》
      https://spaces.ac.cn/archives/8337

运行：python ch21_conditional_layernorm.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(2021)

# ----------------------------------------------------------------------
# 1. 六个子任务：A 组（宽松）三个 + B 组（严格）三个
#    组内共享一套 gamma/beta 尺度，组间不同，任务间只留少量抖动
# ----------------------------------------------------------------------
D, K = 16, 6
names = ['A-短短', 'A-短长', 'A-长长', 'B-短短', 'B-短长', 'B-长长']

group_g = np.array([rng.normal(0.0, 0.30, D), rng.normal(0.0, 0.55, D)])
group_b = np.array([rng.normal(0.0, 0.15, D), rng.normal(0.0, 0.35, D)])

g = np.zeros((K, D))          # gamma_c - 1
b = np.zeros((K, D))          # beta_c
for k in range(K):
    gid = 0 if k < 3 else 1
    g[k] = group_g[gid] + rng.normal(0.0, 0.05, D)
    b[k] = group_b[gid] + rng.normal(0.0, 0.03, D)

gamma = (1.0 + g).T           # D×K，第 k 列是任务 k 的缩放
beta = b.T                    # D×K，第 k 列是任务 k 的平移

# ----------------------------------------------------------------------
# 2. 共享编码器输出的一个 token 表示 h，经 LN 标准化为 z
# ----------------------------------------------------------------------
h = rng.normal(1.0, 2.0, D)
mu, sigma = h.mean(), h.std() + 1e-6
z = (h - mu) / sigma
z = z - z.mean()              # LN 输出零均值（数值上再校一次）
z = z / (z.std() + 1e-6)

# 条件 LN：同一个 z，六种条件
out = gamma * z[:, None] + beta          # D×K
out = out / np.linalg.norm(out, axis=0, keepdims=True)   # 便于比较方向

# 两两差异：1 - cos
dist = np.zeros((K, K))
for i in range(K):
    for j in range(K):
        dist[i, j] = max(0.0, 1.0 - float(out[:, i] @ out[:, j]))

def block_mean(M, rows, cols):
    return float(np.mean([M[i, j] for i in rows for j in cols if i != j]))

A_idx, B_idx = range(3), range(3, 6)
d_aa = block_mean(dist, A_idx, A_idx)
d_bb = block_mean(dist, B_idx, B_idx)
d_ab = block_mean(dist, A_idx, B_idx)

# 两个条件造成的相对 L2 差异（未归一化的输出）
raw = gamma * z[:, None] + beta
rel_ab = float(np.linalg.norm(raw[:, 0] - raw[:, 3]) / np.linalg.norm(raw[:, 0]))
rel_max = float(max(np.linalg.norm(raw[:, i] - raw[:, j]) / np.linalg.norm(raw[:, i])
                    for i in range(K) for j in range(K) if i != j))

print('=== 条件 LayerNorm（D=%d, K=%d）===' % (D, K))
print('[1] 表示差异 1-cos：A 组内 %.4f，B 组内 %.4f，跨组 %.4f'
      % (d_aa, d_bb, d_ab))
print('    单个 token 的相对 L2 差异：A-短短 与 B-短短 = %.4f，六条件最大 = %.4f'
      % (rel_ab, rel_max))

# ----------------------------------------------------------------------
# 3. 等价性：CLN 就是任务专属的“对角缩放 + 平移”
# ----------------------------------------------------------------------
manual = np.stack([np.diag(gamma[:, k]) @ z + beta[:, k] for k in range(K)], axis=1)
err = float(np.abs(raw - manual).max())
print('[2] 与 diag(gamma_c) z + beta_c 的逐元素最大误差 = %.2e（浮点精度）' % err)

# 若真给每个任务一层全连接 W_c z + b_c，CLN 省掉的是非对角部分
A_off = rng.normal(0.0, 0.25, (D, D))
np.fill_diagonal(A_off, 0.0)
k0 = 3
W = np.diag(gamma[:, k0]) + A_off
resid = float(np.linalg.norm(A_off @ z) / np.linalg.norm(W @ z + beta[:, k0]))
print('[3] 全连接层的非对角残差 ||A_c z|| / ||W_c z + b_c|| = %.4f；'
      '非对角参数 D(D-1) = %d 个/任务' % (resid, D * (D - 1)))

# ----------------------------------------------------------------------
# 4. 参数增量：D=768、K=6、L=12、d_ff=3072 的编码器
# ----------------------------------------------------------------------
D_enc, L, d_ff, d_ada = 768, 12, 3072, 64
p_enc = 110_000_000
p_cln = 2 * D_enc * K * L
p_ffn = K * L * 2 * D_enc * d_ff
p_ada = K * L * 2 * D_enc * d_ada
print('[4] 参数：条件 LN 共 %d 个；每任务前馈共 %.3e 个（%.1f 倍）；'
      '每任务 Adapter 共 %.3e 个'
      % (p_cln, p_ffn, p_ffn / p_cln, p_ada))
print('    条件 LN 仅占共享编码器的 %.2f%%；相对前馈层只花 1/d_ff = 1/%d'
      % (100.0 * p_cln / p_enc, d_ff))

# ----------------------------------------------------------------------
# 5. 作图
# ----------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.8))

im = ax[0].imshow(dist, cmap='Blues')
ax[0].set_xticks(range(K))
ax[0].set_xticklabels(names, rotation=40, ha='right', fontsize=8)
ax[0].set_yticks(range(K))
ax[0].set_yticklabels(names, fontsize=8)
for i in range(K):
    for j in range(K):
        ax[0].text(j, i, '%.2f' % dist[i, j], ha='center', va='center',
                   fontsize=7.5, color='white' if dist[i, j] > dist.max() * 0.6 else 'black')
for p in (2.5,):
    ax[0].axhline(p, color='crimson', lw=1.4)
    ax[0].axvline(p, color='crimson', lw=1.4)
ax[0].set_title('同一输入在六种条件下的表示差异 $1-\\cos$', fontsize=11)
ax[0].set_xlabel('任务条件 c')
ax[0].set_ylabel('任务条件 c')
cb = fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.03)
cb.set_label('1 - 余弦相似度')

labels = ['共享编码器\n(1.1e8, 参考)', '条件 LayerNorm', '每任务 Adapter\n(瓶颈 64)', '每任务前馈层\n(2D×3072)']
values = [p_enc, p_cln, p_ada, p_ffn]
colors = ['#9aa5b1', '#2a9d8f', '#e9c46a', '#e76f51']
bars = ax[1].bar(range(4), values, color=colors, label=['共享编码器', '条件 LN 增量',
                                                       'Adapter 增量', '前馈层增量'])
ax[1].set_yscale('log')
ax[1].set_xticks(range(4))
ax[1].set_xticklabels(labels, fontsize=8)
ax[1].set_ylabel('参数量（对数刻度）')
ax[1].set_title('D=768, K=6, L=12 时的参数预算', fontsize=11)
ax[1].set_xlabel('参数放置方式')
for rect, v in zip(bars, values):
    ax[1].text(rect.get_x() + rect.get_width() / 2, v * 1.35,
               '%.2e' % v if v >= 1e5 else '%d' % v,
               ha='center', va='bottom', fontsize=8)
ax[1].set_ylim(1e4, 2e10)
ax[1].legend(loc='upper left', fontsize=8, frameon=False)
ax[1].grid(axis='y', ls=':', lw=0.6, alpha=0.6)

plt.tight_layout()
plt.savefig('fig_04_21_conditional_layernorm.png', dpi=130)
print('已保存 fig_04_21_conditional_layernorm.png')
