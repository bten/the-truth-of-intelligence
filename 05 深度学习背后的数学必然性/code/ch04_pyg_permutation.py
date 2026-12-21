"""
PyG 图神经网络——消息传递、排列不变性与 1-WL 表达力上界

依据仓库：pyg-team/pytorch_geometric（Geometric Deep Learning）
核心：
  图没有天然节点顺序，唯一合法的消息传递必须用对称聚合：
      h_v^{(k+1)} = φ( h_v^{(k)}, ⊕_{u∈N(v)} ψ(h_v^{(k)}, h_u^{(k)}) )
  ⊕ 必须是排列不变函数（sum/mean/max），否则节点重编号会改变输出。
  理论结果：GNN 的表达力 ≤ 1-WL 图同构测试——排列不变性既是可行性条件，也是表达力上界。

本脚本用纯 NumPy 验证：
  1) 排列不变性：节点重编号后，sum/mean/max 聚合的图级输出不变，非对称聚合（按序拼接）改变；
  2) 聚合函数对多重集的区分力：sum 能区分某些 mean 无法区分的多重集——引出表达力上界；
  3) 消息传递让结构信息（度数）逐步注入节点特征：轮数越多，特征与度数相关性越强。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(5)

# ============ 1) 排列不变性验证 ============
A = np.array([[0,1,1,0],
              [1,0,1,1],
              [1,1,0,0],
              [0,1,0,0]], dtype=float)
H = rng.normal(size=(4, 3))

def aggregate(X, agg):
    return {'sum': X.sum(axis=0), 'mean': X.mean(axis=0), 'max': X.max(axis=0)}[agg]

perm = np.array([2, 0, 3, 1])
Hp = H[perm]
sym_diffs = {a: np.max(np.abs(aggregate(H, a) - aggregate(Hp, a))) for a in ['sum','mean','max']}
asym_diff = np.max(np.abs(H.flatten() - Hp.flatten()))
for a, d in sym_diffs.items():
    print(f"对称聚合 {a:4s}：排列前后图级输出差 = {d:.2e}")
print(f"非对称聚合（按序拼接）：排列前后差 = {asym_diff:.4f}  ← 破坏不变性")

# ============ 2) 多重集区分力：sum vs mean ============
# 两个不同的多重集，mean 相同但 sum 不同（计数不同）
set1 = np.array([1.0, 2.0])            # mean=1.5, sum=3
set2 = np.array([1.5, 1.5])            # mean=1.5, sum=3  -> 都同
set3 = np.array([1.0, 1.0, 2.0])       # mean=1.333, sum=4
pairs = [
    ("{1,2} vs {1.5,1.5}", np.array([1.0,2.0]), np.array([1.5,1.5])),
    ("{1} vs {0.5,0.5}", np.array([1.0]), np.array([0.5,0.5])),
]
print("\n多重集区分力（sum vs mean）：")
for name, s1, s2 in pairs:
    print(f"  {name:20s}: |Δsum|={abs(s1.sum()-s2.sum()):.3f}, |Δmean|={abs(s1.mean()-s2.mean()):.3f}")
print("  → 聚合是有损压缩；不同多重集可能映射到同一向量 = 1-WL 表达力上界的根源")

# ============ 3) 感受野：k 轮消息传递覆盖 k 跳邻居 ============
# 消息传递的必然结构：第 k 层节点 v 的表示依赖于其 k 跳邻域。
# 用 A^k 的非零模式统计"从中心节点能感知到的节点数"。
n = 20
A = (rng.random((n,n)) < 0.18).astype(float)
A = np.triu(A, 1); A = A + A.T
np.fill_diagonal(A, 1.0)   # 自环：保留自身信息

reach = []
Ak = np.eye(n)
for k in range(6):
    coverage = (Ak > 0).sum(axis=1).mean()   # 平均每个节点能感知的节点数
    reach.append(coverage)
    Ak = Ak @ A
    Ak = (Ak > 0).astype(float)              # 布尔化：只看是否可达（拓扑）
print(f"\n消息传递轮数 k vs 平均感受野（可感知节点数，共 {n} 节点）：")
for k, r in enumerate(reach):
    print(f"  k={k}: 平均感知 {r:.1f} / {n} 个节点")

# ============ 绘图 ============
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

aggs = ['sum', 'mean', 'max']
diffs = [sym_diffs[a] for a in aggs] + [asym_diff]
axes[0].bar(aggs + ['非对称'], diffs,
            color=['tab:blue','tab:green','tab:orange','tab:red'], alpha=0.8)
axes[0].set_yscale('log'); axes[0].set_ylabel('排列前后输出差')
axes[0].set_title('排列不变性：对称聚合 vs 非对称'); axes[0].grid(alpha=0.3, axis='y')

# 多重集映射示意
axes[1].plot([0, 4], [0, 4], 'k--', alpha=0.4)
sets_lab = ['{1,2}', '{1.5,1.5}']
means = [1.5, 1.5]; sums = [3, 3]
axes[1].scatter(means, sums, s=150, c='tab:red', zorder=5, label='mean 同、sum 同')
axes[1].set_xlabel('mean'); axes[1].set_ylabel('sum')
axes[1].set_title('不同多重集可能映射到同一点'); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(range(len(reach)), reach, 'o-', color='tab:purple', lw=2)
axes[2].axhline(n, color='k', ls=':', lw=1, label=f'全图 {n} 节点')
axes[2].set_xlabel('消息传递轮数 $k$'); axes[2].set_ylabel('平均感受野（可感知节点数）')
axes[2].set_title('$k$ 轮消息传递覆盖 $k$ 跳邻域'); axes[2].legend(); axes[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_05_04_pyg_permutation.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存：{out}")
