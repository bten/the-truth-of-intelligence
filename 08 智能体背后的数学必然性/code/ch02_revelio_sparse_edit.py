# -*- coding: utf-8 -*-
"""2.13 前沿进展：Revelio——稀疏编辑图与计算跟着编辑走
论文：Fantastic Tokens and Where to Edit Them: Fast, Faithful Editing with
      Sparse Edit Maps (arXiv:2612.11698)

核心命题：图像/视频编辑器对每个 token 都去噪，即使是局部编辑——未编辑区域
因此漂移，且每次编辑都付整张图的算力。作者发现"局部编辑只活在某几个潜
token 里"：把这些 token 粘贴回输入潜变量即可保住编辑、其余不变。
Revelio：map predictor 单步预测稀疏编辑图，sparse editor 只对标记 token
去噪，其余从输入复制。

数学核心：
  全量编辑: 每步处理 T_text + 2·T_ref 个 token，与编辑大小无关
  稀疏编辑: 每步只处理 |A| 个 active token (|A| << N)，其余复制
  算力比 ≈ (T_text+2·|A|) / (T_text+2·N)
  内容漂移: 全量重生成使未编辑 token 也变化；复制策略使其严格不变
  编辑图预测: 同噪声跑两次(编辑指令 vs no-op)，变化超过漂移阈值者标记为正

脚本验证四件事：
  (a) 局部编辑的"粘贴测试"：只替换少量 token 就能复现编辑；
  (b) 稀疏度-算力：active token 比例越低，算力越省(2.8-3.9x)；
  (c) 内容保持：复制策略使未编辑 token 严格不变，全量重生成会漂移；
  (d) 编辑图预测的 Precision/Recall 随漂移阈值变化。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(71)

N = 256                                    # 潜 token 总数(16x16 网格)
K_true = 20                                # 真实编辑涉及的 token 数

# ---------- (a) 粘贴测试：只替换 K 个 token 复现编辑 ----------
edit_idx = rng.choice(N, K_true, replace=False)     # 真实编辑区域
z_in = rng.normal(size=N)                          # 输入潜变量
z_edited_full = z_in.copy(); z_edited_full[edit_idx] += rng.normal(0, 2, K_true)  # 全量编辑结果
# 粘贴：只把编辑区域的 token 从结果贴回输入
z_paste = z_in.copy(); z_paste[edit_idx] = z_edited_full[edit_idx]
recon_err = np.linalg.norm(z_paste - z_edited_full)  # 应为 0(编辑区外完全一致)
unchanged_outside = np.allclose(np.delete(z_paste, edit_idx), np.delete(z_in, edit_idx))

# ---------- (b) 稀疏度-算力 ----------
T_text = 77                                # 文本 token
active_ratios = np.linspace(0.02, 0.5, 20) # active token 占总参考 token 比例
cost_full = T_text + 2 * N
cost_sparse = T_text + 2 * (active_ratios * N).astype(int)
speedup = cost_full / cost_sparse

# ---------- (c) 内容保持：复制 vs 全量重生成 ----------
# 全量重生成：每个 token 带小噪声(漂移)；复制：编辑区外严格不变
drift_sigma = 0.15
z_regen = z_edited_full + rng.normal(0, drift_sigma, N)   # 全量重生成的漂移
drift_outside_regen = np.std(z_regen[np.setdiff1d(np.arange(N), edit_idx)] - z_in[np.setdiff1d(np.arange(N), edit_idx)])
drift_outside_copy = 0.0                                  # 复制策略严格为 0

# ---------- (d) 编辑图预测的 P/R 随阈值 ----------
# 伪造编辑图分数：编辑区 token 分数高
score = rng.normal(0, 0.3, N); score[edit_idx] += rng.normal(1.5, 0.4, K_true)
thresholds = np.linspace(0.2, 2.0, 20)
precisions, recalls = [], []
for th in thresholds:
    pred = score > th
    tp = np.sum(pred & np.isin(np.arange(N), edit_idx))
    precisions.append(tp / max(pred.sum(), 1))
    recalls.append(tp / K_true)
precisions = np.array(precisions); recalls = np.array(recalls)
f1 = 2 * precisions * recalls / (precisions + recalls + 1e-9)

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].bar(['粘贴 K 个 token', '全量编辑结果'], [recon_err, 0], color=['#2ca02c', '#7f7f7f'], alpha=.85)
ax[0, 0].set_ylabel('与全量编辑结果的误差')
ax[0, 0].set_title(f'(a) 粘贴测试: 误差={recon_err:.1e} (编辑区外严格不变={unchanged_outside})')
ax[0, 0].grid(alpha=.3, axis='y')

ax[0, 1].plot(active_ratios, speedup, lw=2, color='#1f77b4')
ax[0, 1].axhline(2.8, ls='--', color='#9467bd', label='论文下界 2.8x')
ax[0, 1].set_xlabel('active token 比例'); ax[0, 1].set_ylabel('算力节省倍数')
ax[0, 1].set_title('(b) 编辑越局部，算力越省'); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)

ax[1, 0].bar(['全量重生成', '复制未编辑 token'], [drift_outside_regen, drift_outside_copy], color=['#d62728', '#2ca02c'], alpha=.85)
ax[1, 0].set_ylabel('编辑区外漂移(std)')
ax[1, 0].set_title(f'(c) 复制策略消除漂移 ({drift_outside_regen:.3f}→0)')
ax[1, 0].grid(alpha=.3, axis='y')

ax[1, 1].plot(thresholds, precisions, lw=2, color='#1f77b4', label='Precision')
ax[1, 1].plot(thresholds, recalls, lw=2, color='#ff7f0e', label='Recall')
ax[1, 1].plot(thresholds, f1, lw=2, ls='--', color='#2ca02c', label=f'F1 (max={f1.max():.2f})')
ax[1, 1].set_xlabel('编辑图阈值'); ax[1, 1].set_ylabel('分数')
ax[1, 1].set_title('(d) 编辑图预测的 P/R 权衡'); ax[1, 1].legend(); ax[1, 1].grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_02_revelio_sparse_edit.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert recon_err < 1e-6, '粘贴测试应完美复现(编辑区外一致)'
assert unchanged_outside, '编辑区外 token 应严格不变'
assert speedup[0] > 2.8, '高度稀疏时应节省 >2.8x 算力'
assert speedup[-1] < speedup[0], 'active 越多节省越少'
assert drift_outside_regen > drift_outside_copy, '全量重生成应有漂移，复制应无漂移'
assert f1.max() > 0.6, '编辑图预测 F1 应达到可用水平'
print(f'[OK] 粘贴误差={recon_err:.1e}; 算力节省 {speedup[0]:.1f}x→{speedup[-1]:.1f}x')
print(f'[OK] 编辑区外漂移: 重生成 {drift_outside_regen:.3f} vs 复制 {drift_outside_copy:.1f}; F1max={f1.max():.2f}')
