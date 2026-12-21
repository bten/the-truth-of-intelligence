# -*- coding: utf-8 -*-
"""
EMO：基于最优传输思想设计的分类损失函数
  - 交叉熵等价于最小化 KL(tau || p)；
  - 目标为 one-hot 时，推土机距离化为 C[p,tau] = sum_i p_i c_{i,t}；
  - 取成本 c_{i,t} = 1 - cos(e_i, e_t)，即得 EMO = 1 - <sum_i p_i e_i/||e_i||, e_t/||e_t||>。

参考：苏剑林《EMO：基于最优传输思想设计的分类损失函数》
      https://spaces.ac.cn/archives/9797

运行：python ch08_emo_loss.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(7)
n, d = 12, 16                      # 词表大小与 embedding 维度
E = rng.normal(size=(n, d))
E /= np.linalg.norm(E, axis=1, keepdims=True)
COS = E @ E.T                      # 固定成本所需的余弦相似度矩阵
tgt = 0
near = int(np.argsort(COS[:, tgt])[-2])   # 除自身外最相似的类别

print("词表 n=%d, embedding 维度 d=%d" % (n, d))
print("目标类别 t=0，最相似类别 s=%d，cos(s,t)=%.6f" % (near, COS[near, tgt]))


def ce(p):
    """交叉熵损失 -log p_t。"""
    return -np.log(p[tgt])


def emo(p):
    """EMO：1 - <加权 embedding 方向, 目标 embedding 方向>。"""
    return 1.0 - float(p @ COS[:, tgt])


def hard_emd(p):
    """成本取 1 - delta_{i,t} 时的退化 EMD，即 1 - p_t。"""
    return float(np.sum(p * (1.0 - np.eye(n)[tgt])))


# 1) 目标类概率变化时两种损失的对比
print("\n[1] 目标类概率 p_t 扫描（其余质量均匀分配）")
for pt in (0.90, 0.50, 0.10, 0.02):
    p = np.full(n, (1.0 - pt) / (n - 1))
    p[tgt] = pt
    print("  p_t=%.2f  CE=%.6f  EMO=%.6f  1-p_t=%.6f" %
          (pt, ce(p), emo(p), hard_emd(p)))

# 2) 把全部概率押在"近义类别"上
p = np.zeros(n)
p[near] = 1.0
p[tgt] = 1e-300
print("\n[2] 全部概率押在最相似类别 s=%d 上" % near)
print("  CE=%.6f  EMO=%.6f  1-cos(s,t)=%.6f" %
      (ce(p), emo(p), 1.0 - COS[near, tgt]))

# 3) 成本矩阵与 EMD 上界的数值一致性
p = rng.random(n)
p /= p.sum()
C = 1.0 - COS
bound = float(np.sum(np.outer(p, np.eye(n)[tgt]) * C))   # sum_i p_i c_{i,t}
print("\n[3] 公式核验：sum_i p_i c_{i,t} = %.10f，EMO = %.10f，差 = %.2e"
      % (bound, emo(p), abs(bound - emo(p))))

# 4) 梯度幅度：EMO 对预测概率的梯度有界，交叉熵在 p_t -> 0 时发散
pt = 1e-12
print("\n[4] p_t=%.0e 时 |dCE/dp_t| = %.3e，|dEMO/dp_i| 的上界 = %.6f"
      % (pt, 1.0 / pt, np.max(np.abs(COS[:, tgt]))))

# 5) 近义类别质量增加时，CE 无界而 EMO 有界
ms = np.linspace(0.0, 0.999, 200)
ce_m = -np.log(np.maximum(1.0 - ms, 1e-12))
emo_m = 1.0 - ((1.0 - ms) + ms * COS[near, tgt])
print("\n[5] 近义类质量 m=0.9 时：CE=%.6f，EMO=%.6f（上界 %.6f）"
      % (ce_m[180], emo_m[180], 1.0 - COS[near, tgt]))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

ps = np.linspace(0.01, 1.0, 200)
ce_v = -np.log(ps)
emo_v = [emo(np.concatenate(([q], np.full(n - 1, (1 - q) / (n - 1))))) for q in ps]
axes[0].plot(ps, ce_v, 'k-', label='交叉熵 CE')
axes[0].plot(ps, emo_v, 'b-', label='EMO')
axes[0].plot(ps, 1 - ps, 'r--', label='1-p_t（硬成本 EMD）')
axes[0].set_xlabel('目标类概率 p_t')
axes[0].set_ylabel('损失值')
axes[0].set_title('目标类概率与损失')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(ms, ce_m, 'k-', label='CE')
axes[1].plot(ms, emo_m, 'b-', label='EMO')
axes[1].axhline(1 - COS[near, tgt], color='r', ls='--', label='1-cos(s,t) 上界')
axes[1].set_xlabel('押在最相似类别上的质量 m')
axes[1].set_ylabel('损失值')
axes[1].set_title('近义类别被高估时两种损失的行为')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_08_emo_loss.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_04_08_emo_loss.png")
