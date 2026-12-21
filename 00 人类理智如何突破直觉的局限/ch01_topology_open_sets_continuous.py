import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def generate_points(n=50):
    np.random.seed(42)
    points = np.random.rand(n, 2)
    return points

def is_open_set(points, center, radius):
    distances = np.sqrt((points[:, 0] - center[0])**2 + (points[:, 1] - center[1])**2)
    return points[distances < radius]

def continuous_deformation(points):
    theta = np.arctan2(points[:, 1] - 0.5, points[:, 0] - 0.5)
    r = np.sqrt((points[:, 0] - 0.5)**2 + (points[:, 1] - 0.5)**2)
    new_r = r * (1 + 0.3 * np.sin(3 * theta))
    new_x = 0.5 + new_r * np.cos(theta)
    new_y = 0.5 + new_r * np.sin(theta)
    return np.column_stack([new_x, new_y])

def discontinuous_tear(points):
    new_points = points.copy()
    mask = points[:, 0] > 0.5
    new_points[mask, 1] += 0.3
    return new_points

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

original_points = generate_points()
open_set = is_open_set(original_points, center=(0.5, 0.5), radius=0.35)

axes[0].scatter(original_points[:, 0], original_points[:, 1], c='gray', s=30, label='全集点集')
axes[0].scatter(open_set[:, 0], open_set[:, 1], c='blue', s=40, label='开集(圆心附近)')
axes[0].set_title('原始拓扑空间：开集定义', fontsize=12)
axes[0].legend()
axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1)

deformed_points = continuous_deformation(original_points)
deformed_open_set = continuous_deformation(open_set)

axes[1].scatter(deformed_points[:, 0], deformed_points[:, 1], c='gray', s=30)
axes[1].scatter(deformed_open_set[:, 0], deformed_open_set[:, 1], c='blue', s=40)
axes[1].set_title('连续变形(橡皮膜拉伸)：开集邻域的像仍连成一片', fontsize=12)
axes[1].set_xlim(0, 1)
axes[1].set_ylim(0, 1)

torn_points = discontinuous_tear(original_points)
torn_open_set = discontinuous_tear(open_set)

axes[2].scatter(torn_points[:, 0], torn_points[:, 1], c='gray', s=30)
axes[2].scatter(torn_open_set[:, 0], torn_open_set[:, 1], c='red', s=40, label='原开集像(撕裂后断开)')
axes[2].set_title('不连续变形(撕裂)：像被扯成两块', fontsize=12)
axes[2].legend()
axes[2].set_xlim(0, 1)
axes[2].set_ylim(0, 1)

plt.tight_layout()
plt.savefig('fig_00_01_01.png', dpi=150)
plt.show()

print("拓扑不变量验证：")
print(f"原始开集点数: {len(open_set)}")
print(f"连续变形后开集点数: {len(deformed_open_set)} (保持不变)")
print(f"撕裂变形后像点数: {len(torn_open_set)} (保持不变，但被断线扯开)")
print("\n结论：图示为开集在映射下的像；连续性的严格定义是开集的原像仍为开集（定理 1.1）。撕裂映射在断线处不连续，跨线的像被扯开。")