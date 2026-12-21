import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def generate_two_moons(n_samples=2500):
    n1 = n_samples // 2
    n2 = n_samples - n1
    theta1 = np.linspace(0, np.pi, n1)
    theta2 = np.linspace(0, np.pi, n2)
    x1 = np.column_stack([np.cos(theta1), np.sin(theta1)])
    x2 = np.column_stack([1.0 - np.cos(theta2), 0.5 - np.sin(theta2)])
    data = np.vstack([x1, x2]) + np.random.normal(0, 0.05, (n_samples, 2))
    return data * 1.5

np.random.seed(42)
X_data = generate_two_moons()

alphas_bar = [0.85, 0.35, 0.02]
fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0))

axes[0].scatter(X_data[:,0], X_data[:,1], s=4, color='crimson', alpha=0.6)
axes[0].set_title('0. 原始双月流形 $\\mathbf{x}_0$', fontsize=12); axes[0].grid(True, alpha=0.2)

for idx, a_bar in enumerate(alphas_bar):
    noise = np.random.normal(0, 1, X_data.shape)
    x_t = np.sqrt(a_bar) * X_data + np.sqrt(1 - a_bar) * noise
    axes[idx+1].scatter(x_t[:,0], x_t[:,1], s=4, color='steelblue', alpha=0.5)
    axes[idx+1].set_title(f'正向加噪时刻 (保留量 alpha_t={a_bar})', fontsize=12)
    axes[idx+1].grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig('fig_05_10_01.png', dpi=150)
plt.show()

print("正在从全无序白噪声场启动逆向常微分退火流还原 ...")
x_reverse = np.random.normal(0, 1.5, (2000, 2))

steps = 60
for s in range(steps):
    noise_lvl = 1.5 * (1.0 - s / steps) + 0.1
    diffs = X_data[None, :, :] - x_reverse[:, None, :]
    weights = np.exp(-0.5 * np.sum(diffs**2, axis=-1) / (noise_lvl**2))
    weights /= (np.sum(weights, axis=1, keepdims=True) + 1e-8)
    score_force = np.sum(weights[:, :, None] * diffs, axis=1) / (noise_lvl**2)
    
    x_reverse += 0.08 * score_force + np.random.normal(0, noise_lvl*0.05, x_reverse.shape)

fig2, ax2 = plt.subplots(figsize=(7.5, 5.5))
ax2.scatter(x_reverse[:,0], x_reverse[:,1], s=8, color='darkgreen', alpha=0.7, label='逆向扩散退火生动还原的伪造样本')
ax2.set_title('热力学时光倒流奇迹：单纯依据分数推力场还原绝美双月流形！', fontsize=13)
ax2.legend(); ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_02.png', dpi=150)
plt.show()
