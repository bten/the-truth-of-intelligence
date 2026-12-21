import numpy as np
import matplotlib.pyplot as plt
import math

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def euclidean_volume(R, n_dim=2):
    return (np.pi ** (n_dim / 2) / math.gamma(n_dim / 2 + 1)) * (R ** n_dim)

def tree_volume(R, branching_factor=2):
    return (branching_factor ** (R + 1) - 1) / (branching_factor - 1)

max_depth = 10
depths = np.arange(1, max_depth + 1)

euclidean_2d = [euclidean_volume(d) for d in depths]
euclidean_3d = [euclidean_volume(d, n_dim=3) for d in depths]
binary_tree = [tree_volume(d) for d in depths]
ternary_tree = [tree_volume(d, branching_factor=3) for d in depths]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].plot(depths, euclidean_2d, 'b-o', markersize=6, label='2D欧氏空间体积')
axes[0].plot(depths, euclidean_3d, 'g-s', markersize=6, label='3D欧氏空间体积')
axes[0].plot(depths, binary_tree, 'r-^', markersize=6, label='二叉树节点数')
axes[0].plot(depths, ternary_tree, 'm-v', markersize=6, label='三叉树节点数')
axes[0].set_title('欧氏空间 vs 树空间体积增长对比(线性刻度)', fontsize=12)
axes[0].set_xlabel('层级深度 R')
axes[0].set_ylabel('体积/节点数')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].semilogy(depths, euclidean_2d, 'b-o', markersize=6, label='2D欧氏空间体积')
axes[1].semilogy(depths, euclidean_3d, 'g-s', markersize=6, label='3D欧氏空间体积')
axes[1].semilogy(depths, binary_tree, 'r-^', markersize=6, label='二叉树节点数')
axes[1].semilogy(depths, ternary_tree, 'm-v', markersize=6, label='三叉树节点数')
axes[1].set_title('欧氏空间 vs 树空间体积增长对比(对数刻度)', fontsize=12)
axes[1].set_xlabel('层级深度 R')
axes[1].set_ylabel('体积/节点数(对数)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_00_07_01.png', dpi=150)
plt.show()

print("体积增长验证：")
print(f"深度 R=10 时：")
print(f"  2D欧氏空间体积: {euclidean_2d[-1]:.2f}")
print(f"  3D欧氏空间体积: {euclidean_3d[-1]:.2f}")
print(f"  二叉树节点数: {binary_tree[-1]:.0f}")
print(f"  三叉树节点数: {ternary_tree[-1]:.0f}")
print(f"\n深度 R=30 时：")
print(f"  二叉树节点数: {tree_volume(30):.2e}")
print(f"  三叉树节点数: {tree_volume(30, branching_factor=3):.2e}")
print(f"  需要的欧氏半径: {np.sqrt(tree_volume(30) / np.pi):.2e}")
print("\n关键洞察：")
print("- 欧氏空间体积按多项式增长：O(R^n)")
print("- 树空间体积按指数增长：O(b^R)")
print("- 指数增长永远超越多项式增长！")
print("- 这就是为什么知识图谱、分类体系等层级数据需要双曲空间！")