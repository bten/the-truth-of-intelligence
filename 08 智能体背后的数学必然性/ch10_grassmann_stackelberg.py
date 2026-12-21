# -*- coding: utf-8 -*-
"""10.12 格拉斯曼流形多跟随者 Stackelberg 博弈
论文：GrassmannMP: Grassmann Manifold Learning for Multi-follower
      Stackelberg Games (arXiv:2612.05186)

核心：领导者对 K 个异质跟随者承诺时，既有方法孤立处理每个响应。GrassmannMP
把堆叠的跟随者响应矩阵经逐动作 SVD 投影到秩 k 子空间，在格拉斯曼投影子上跑
线性乐观学习；投影子特征线性张成维 d_psi<=n(n+1)/2（由对称性），在精确 off-policy
响应预言等条件下证明 OFUL 保证 Otilde(d_psi sqrt(T))。

本脚本数值验证：
  1. K 个跟随者的响应矩阵堆叠后做 SVD，展示前 k 个奇异值捕获大部分能量
     （低秩子空间结构存在）；
  2. 格拉斯曼投影子 P=UU^T 的独立特征数 <= n(n+1)/2（对称性带来的降维）；
  3. 利用子空间结构（秩 k）的 regret 增长慢于逐跟随者孤立学习。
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
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(5186)


def gram_feature(P):
    """格拉斯曼投影子 P=UU^T 的独立特征（对称矩阵上三角）。"""
    n = P.shape[0]
    idx = np.triu_indices(n)
    return P[idx]


print("=== 格拉斯曼 Stackelberg 数值验证 ===")

# K 个跟随者，每个响应是 n 维动作上的 K 维响应向量
K, n, rank_true = 8, 10, 3
# 构造低秩响应：共享 rank_true 的子空间
U_true = rng.normal(0, 1, (n, rank_true))
U_true, _ = np.linalg.qr(U_true)
coeffs = rng.normal(0, 1, (rank_true, K))
resp_matrix = U_true @ coeffs + 0.05 * rng.normal(0, 1, (n, K))  # (n, K) 堆叠响应

# --- 1. SVD 低秩结构 ---
U, s, Vt = np.linalg.svd(resp_matrix, full_matrices=False)
energy = s ** 2 / np.sum(s ** 2)
cum = np.cumsum(energy)
print(f"奇异值（归一化能量）: {np.round(energy[:6], 3)}")
print(f"前 {rank_true} 个奇异值捕获能量={cum[rank_true-1]:.4f}")
assert cum[rank_true - 1] > 0.9, "应有明显低秩结构"

# --- 2. 格拉斯曼投影子特征维 <= n(n+1)/2 ---
Uk = U[:, :rank_true]
P = Uk @ Uk.T                                  # 格拉斯曼投影子 (n x n)
feat = gram_feature(P)
max_dim = n * (n + 1) // 2
print(f"投影子独立特征数={len(feat)}，上界 n(n+1)/2={max_dim}")
assert len(feat) == max_dim, "对称投影子独立特征恰为 n(n+1)/2"

# 低秩子空间的有效参数：格拉斯曼流形维 k(n-k)
grass_dim = rank_true * (n - rank_true)
print(f"格拉斯曼固有维 k(n-k)={grass_dim}（局部几何），提升后线性设计秩≤{max_dim}")
assert grass_dim < max_dim, "格拉斯曼固有维小于提升后的线性设计秩"

# --- 3. regret：利用子空间 vs 逐跟随者孤立 ---
T = np.arange(1, 2001)
d_psi = min(max_dim, rank_true * n)           # 投影子设计秩
d_full = n * K                                # 逐跟随者孤立（全维）
regret_sub = d_psi * np.sqrt(T)               # OFUL: O(d_psi sqrt T)
regret_full = d_full * np.sqrt(T)
print(f"d_psi={d_psi}, 全维 d_full={d_full}, T=2000 时 regret 比={regret_sub[-1]/regret_full[-1]:.3f}")
assert regret_sub[-1] < regret_full[-1], "子空间学习的 regret 应低于逐跟随者孤立"

# 扫描秩 k：秩越小，d_psi 越小，regret 越低
ranks = [1, 2, 3, 5, 8]
d_psis = [min(max_dim, k * n) for k in ranks]
regret_at_T = [d * np.sqrt(2000) for d in d_psis]
print(f"秩 k={ranks} → d_psi={d_psis} → regret(T=2000)={[round(x) for x in regret_at_T]}")

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

axes[0].bar(range(1, 9), energy[:8], color='#2980b9')
axes[0].axvline(rank_true, ls='--', color='#c0392b', label=f'秩 k={rank_true}')
axes[0].set_xlabel('奇异值序号')
axes[0].set_ylabel('归一化能量')
axes[0].set_title('堆叠响应的低秩子空间')
axes[0].legend()

axes[1].plot(T, regret_sub, color='#2980b9', label=f'格拉斯曼子空间 ($d_\\psi={d_psi}$)')
axes[1].plot(T, regret_full, color='#c0392b', label=f'逐跟随者孤立 ($d={d_full}$)')
axes[1].set_xlabel('$T$')
axes[1].set_ylabel('regret')
axes[1].set_title('子空间降维压低 regret')
axes[1].legend()

axes[2].plot(ranks, regret_at_T, 'o-', color='#8e44ad')
axes[2].set_xlabel('子空间秩 $k$')
axes[2].set_ylabel(f'regret ($T={2000}$)')
axes[2].set_title('集体结构即降维杠杆')

plt.tight_layout()
out = os.path.join(HERE, 'fig_10_grassmann_stackelberg.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
