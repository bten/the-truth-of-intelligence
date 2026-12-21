import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def build_binary_tree(depth):
    nodes = []
    edges = []
    def recurse(d, parent_idx=None, angle_left=0.0, angle_right=2*np.pi):
        idx = len(nodes)
        mid_angle = (angle_left + angle_right) / 2.0
        nodes.append((d, mid_angle))
        if parent_idx is not None:
            edges.append((parent_idx, idx))
        if d < depth:
            recurse(d + 1, idx, angle_left, mid_angle)
            recurse(d + 1, idx, mid_angle, angle_right)
    recurse(0)
    return nodes, edges

tree_nodes, tree_edges = build_binary_tree(depth=4)

euc_coords = []
for d, ang in tree_nodes:
    r = d * 0.23
    euc_coords.append((r * np.cos(ang), r * np.sin(ang)))
euc_coords = np.array(euc_coords)

poincare_coords = []
for d, ang in tree_nodes:
    r_h = np.tanh(d * 0.55)
    poincare_coords.append((r_h * np.cos(ang), r_h * np.sin(ang)))
poincare_coords = np.array(poincare_coords)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))

axes[0].add_artist(plt.Circle((0,0), 1.0, color='gray', fill=False, ls=':', lw=1.5))
for u, v in tree_edges:
    axes[0].plot([euc_coords[u,0], euc_coords[v,0]], [euc_coords[u,1], euc_coords[v,1]], 'r-', lw=1.5, alpha=0.6)
axes[0].scatter(euc_coords[:,0], euc_coords[:,1], c='crimson', s=45, zorder=5)
axes[0].set_title('普通的 2D 欧几里得圆平面直接嵌入\n(随着层深向外，边缘子节点拥挤重叠，无法区分层级)', fontsize=12)
axes[0].set_xlim(-1.1, 1.1); axes[0].set_ylim(-1.1, 1.1); axes[0].axis('off')

axes[1].add_artist(plt.Circle((0,0), 1.0, color='blue', fill=False, ls='-', lw=2.5, label='庞加莱圆盘物理绝对边界 (\\|x\\|=1)'))
for u, v in tree_edges:
    axes[1].plot([poincare_coords[u,0], poincare_coords[v,0]], [poincare_coords[u,1], poincare_coords[v,1]], 'b-', lw=1.8, alpha=0.7)
axes[1].scatter(poincare_coords[:,0], poincare_coords[:,1], c='dodgerblue', edgecolors='k', s=55, zorder=5)
axes[1].set_title('2D 庞加莱双曲圆盘流形 (Poincaré Disk) 嵌入\n(度量随边缘指数发散，树状子孙极其开阔清晰舒展平铺!)', fontsize=12)
axes[1].set_xlim(-1.1, 1.1); axes[1].set_ylim(-1.1, 1.1); axes[1].axis('off')

plt.tight_layout()
plt.savefig('fig_00_08_01.png', dpi=150)
plt.show()