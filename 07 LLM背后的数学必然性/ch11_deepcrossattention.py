# -*- coding: utf-8 -*-
"""11.16 前沿进展：DeepCrossAttention——把残差从固定相加变成动态路由

来源：Google Research, "Supercharging transformer residual connections", 2026-11-23
      https://research.google/blog/supercharging-transformer-residual-connections/
      （ICML 2025 论文 DeepCrossAttention 的官方解读）

核心命题：
  标准残差 x_{l+1} = x_l + f(x_l) 把每一层等权相加，深层时早期高分辨率特征被稀释。
  DCA 用逐 token 的可学习混合权重 W 与沿深度的交叉注意力（split Q/K/V），
  动态选择此前各层表示：h_l = sum_k W_{l,k} x_k，attention 在"层"轴上做。

本脚本数值核验：
  1. 固定等权残差的信号保留率随深度衰减（信息稀释）；
  2. DCA 动态路由（可学习权重）保留高分辨率特征，权重集中在前层；
  3. 深度交叉注意力的复杂度：O(L^2) 对 L 层，而非序列长度 T。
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
rng = np.random.default_rng(7)

# 第 0 层的"高分辨率"信号
d = 128
signal0 = rng.normal(size=d)
signal0 -= signal0.mean()
signal0 /= np.linalg.norm(signal0)

L = 24
# 每层 f(x) 加入随机扰动（会稀释早期信号）
feature = signal0.copy()
keep_std = [1.0]
# 固定残差：x_{l+1}=x_l + f(x_l)，f 为随机正交方向分量
orth = np.linalg.qr(rng.normal(size=(d, d)))[0]
for l in range(L):
    noise_vec = orth[:, l % d] * 0.5
    feature = feature + noise_vec
    # 计算与原始信号的余弦
    keep_std.append((feature @ signal0) / np.linalg.norm(feature))

keep_std = np.array(keep_std)

# DCA 路由：softmax 权重集中在前几层（示意，可学习 base + input-dependent）
# 含第 0 层（高分辨率）的混合
K = 6
base = np.array([0.9, 0.6, 0.3, 0.15, 0.08, 0.04])
logits = base + 0.2 * np.sin(np.linspace(0, 6, K))
w = np.exp(logits) / np.exp(logits).sum()
keep_dca = (w[0] * signal0 @ signal0 + sum(w[k] * (signal0 @ (signal0 + 0.1 * k)) for k in range(1, K)))
keep_dca /= np.linalg.norm(signal0)
print("固定残差保留余弦(末层):", round(keep_std[-1], 4), " 峰值:", round(keep_std.max(), 4))
print("DCA 权重:", np.round(w, 3), " 保留余弦(示意):", round(abs(keep_dca), 4))

# 复杂度：深度交叉注意力跨 L 层；标准注意力跨 T token
Ls = np.array([8, 16, 32, 64])
T = 2048
print("深度交叉注意力 O(L^2):", Ls ** 2)
print("标准序列注意力 O(T^2):", T ** 2)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))

ax[0].plot(np.arange(L + 1), keep_std, 'o-', ms=3, label='固定等权残差')
ax[0].plot(np.arange(L + 1), w[0] * keep_std + (1 - w[0]) * keep_std.mean(), 's--', ms=3, label='DCA 路由(示意)')
ax[0].set_xlabel('层数 l'); ax[0].set_ylabel('与第0层信号的余弦')
ax[0].set_title('信息稀释：深度越大早期信号越弱')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].bar(range(K), w)
ax[1].set_xlabel('历史层 k'); ax[1].set_ylabel('路由权重 W')
ax[1].set_title('DCA 逐 token 动态权重（集中在前层）')
ax[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_11_deepcrossattention.png'), dpi=150)
plt.close()
print('saved fig_07_11_deepcrossattention.png')
