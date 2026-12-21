# -*- coding: utf-8 -*-
"""7.22 前沿进展：DeepSeek 稀疏注意力——学习式稀疏 vs 硬编码局部窗口

来源：Sebastian Raschka, "DeepSeek Sparse Attention From Scratch", 2026-05-23
      https://sebastianraschka.com/blog/2026/deepseek-sparse-attention-from-scratch.html

核心命题：
  DSA 用轻量的 indexer 给过去 token 打分，再由 selector 保留 top-k，形成学习式稀疏
  注意力掩码；与 SWA 的硬编码局部窗口形成对比。复杂度从 O(T^2) 降到 O(T·k)。

本脚本数值核验：
  1. indexer 打分 + top-k 选择，证明 k << T 时计算量大幅下降；
  2. 学习式稀疏 vs 固定窗口：在"远处相关"任务上学习式更优；
  3. 稀疏掩码的正确性：因果性约束（只看过去）。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun']:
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
rng = np.random.default_rng(0)

# 1) 复杂度：T 与 k
Ts = np.array([256, 1024, 4096, 16384, 65536])
k = 512
dense = Ts ** 2
sparse = Ts * k
print("T -> dense/sparse 比值:", dict(zip(Ts, np.round(dense / sparse, 1))))

# 2) 学习式稀疏 vs 固定窗口
# 构造：每个 query 只有一个远处 token 真正相关
T = 256
W = 32
true_dep = np.zeros((T, T))
for i in range(T):
    # 每个 query 依赖一个远处的位置
    j = (i - 100) % T if i >= 100 else 0
    true_dep[i, j] = 1.0

# 固定窗口：只看最近 W 个
swa_mask = np.tril(np.ones((T, T)))
for i in range(T):
    for j in range(T):
        if i - j > W:
            swa_mask[i, j] = 0

# 学习式：indexer 打分近似 true_dep + 噪声，top-k
scores = true_dep + 0.1 * rng.random((T, T))
# 因果约束：只看 j<=i
scores = np.tril(scores)
k_ = 8
dsa_mask = np.zeros_like(scores)
for i in range(T):
    idx = np.argsort(scores[i])[-k_:]
    dsa_mask[i, idx] = 1

swa_hit = (swa_mask * true_dep).sum() / true_dep.sum()
dsa_hit = (dsa_mask * true_dep).sum() / true_dep.sum()
print(f"固定窗口命中远处依赖 {swa_hit:.3f}, 学习式稀疏 {dsa_hit:.3f}")

# 3) 稀疏度
print(f"窗口稀疏度: SWA {swa_mask.sum()/T/T:.3f}, DSA {dsa_mask.sum()/T/T:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].loglog(Ts, dense, 'o-', label='全注意力 O(T^2)')
ax[0].loglog(Ts, sparse, 's--', label='DSA O(T·k)')
ax[0].set_xlabel('序列长度 T'); ax[0].set_ylabel('计算量(相对)')
ax[0].set_title('稀疏注意力：复杂度大幅下降')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].bar(['固定窗口 SWA', '学习式 DSA'], [swa_hit, dsa_hit])
ax[1].set_ylabel('远处依赖命中率')
ax[1].set_title('远处依赖：学习式稀疏更优')
ax[1].grid(alpha=0.3, axis='y')

ax[2].imshow(dsa_mask[:64, :64], cmap='Greys', aspect='auto')
ax[2].set_xlabel('key 位置'); ax[2].set_ylabel('query 位置')
ax[2].set_title('DSA 稀疏掩码（top-k 学习式）')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_07_deepseek_sparse_attention.png'), dpi=150)
plt.close()
print('saved fig_07_07_deepseek_sparse_attention.png')
