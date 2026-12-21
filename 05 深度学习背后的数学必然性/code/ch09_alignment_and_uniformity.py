import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def normalize(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)

np.random.seed(42)
N_samples = 8
base_angles = np.random.uniform(0, 2*np.pi, N_samples)
z_base = np.column_stack([np.cos(base_angles), np.sin(base_angles)])
z_pos  = normalize(z_base + np.random.normal(0, 0.15, (N_samples, 2)))

z_collapse_main = z_base.copy()
z_collapse_pos = z_pos.copy()
lr = 0.1
for _ in range(50):
    diff = z_collapse_pos - z_collapse_main
    z_collapse_main += lr * diff
    z_collapse_pos  -= lr * diff
    z_collapse_main = normalize(z_collapse_main)
    z_collapse_pos  = normalize(z_collapse_pos)

z_uni_main = z_base.copy()
z_uni_pos = z_pos.copy()
for _ in range(120):
    diff_pos = z_uni_pos - z_uni_main
    z_uni_main += lr * diff_pos
    z_uni_pos  -= lr * diff_pos
    
    for i in range(N_samples):
        for j in range(i+1, N_samples):
            repulse_dir = z_uni_main[i] - z_uni_main[j]
            dist_sq = np.sum(repulse_dir**2) + 1e-5
            force = repulse_dir * np.exp(-2.0 * dist_sq) * 0.4
            z_uni_main[i] += force
            z_uni_main[j] -= force
            
    z_uni_main = normalize(z_uni_main)
    z_uni_pos  = normalize(z_uni_pos)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
theta = np.linspace(0, 2*np.pi, 100)

axes[0].plot(np.cos(theta), np.sin(theta), 'k:', alpha=0.3)
for i in range(N_samples):
    axes[0].plot([z_collapse_main[i,0], z_collapse_pos[i,0]], [z_collapse_main[i,1], z_collapse_pos[i,1]], 'r-', lw=2)
    axes[0].plot(z_collapse_main[i,0], z_collapse_main[i,1], 'ro', markersize=8)
axes[0].set_title('无排斥力场：致命表征坍塌 (全点紧缩，丧失全部分类判别力)', fontsize=12)
axes[0].set_xlim(-1.3, 1.3); axes[0].set_ylim(-1.3, 1.3); axes[0].grid(True, alpha=0.2)

axes[1].plot(np.cos(theta), np.sin(theta), 'k:', alpha=0.3)
for i in range(N_samples):
    axes[1].plot([z_uni_main[i,0], z_uni_pos[i,0]], [z_uni_main[i,1], z_uni_pos[i,1]], 'g-', lw=2.5)
    axes[1].plot(z_uni_main[i,0], z_uni_main[i,1], 'bo', markersize=9)
axes[1].set_title('高斯静电斥力对撞对齐：特征点绝美排布于全超球面角分对称中', fontsize=12)
axes[1].set_xlim(-1.3, 1.3); axes[1].set_ylim(-1.3, 1.3); axes[1].grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig('fig_05_09_01.png', dpi=150)
plt.show()