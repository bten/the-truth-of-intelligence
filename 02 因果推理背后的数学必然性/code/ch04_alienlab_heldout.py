"""4.3.8 AlienLab: 反事实定律的干预识别与留出检验（教学验算）。
来源 arXiv:2612.37602
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
D = 4
theta_std = np.array([1.0, -0.5, 0.8, 0.3])
theta_alien = theta_std.copy(); theta_alien[2] = 2.1   # 一条定律被替换

# 被动观测：x 只在一个窄子空间内变化（第 3 维几乎不动）
X_passive = rng.normal(0, 1, (80, D))
X_passive[:, 2] = 0.002 * X_passive[:, 2]     # 被动观测几乎不激发被替换的那一维
y_passive = X_passive @ theta_alien + 0.05 * rng.normal(size=80)
# 主动干预：正交设计覆盖全部变量
X_active = rng.normal(0, 1, (80, D))
y_active = X_active @ theta_alien + 0.02 * rng.normal(size=80)

def fit(X, y): return np.linalg.lstsq(X, y, rcond=None)[0]
th_passive, th_active = fit(X_passive, y_passive), fit(X_active, y_active)
err_passive = np.linalg.norm(th_passive - theta_alien)
err_active = np.linalg.norm(th_active - theta_alien)
assert err_passive > 0.8 and err_active < 0.05
assert abs(th_passive[2] - theta_alien[2]) > 1.0      # 被动观测漏掉被替换定律

# 留出检验：在干预分布之外的新实验上比较"发现异星定律"与"沿用常规定律"
X_held = rng.normal(0, 1, (120, D))
y_held = X_held @ theta_alien
mse_alien = float(np.mean((X_held @ th_active - y_held) ** 2))
mse_std = float(np.mean((X_held @ theta_std - y_held) ** 2))
assert mse_alien < 0.01 * mse_std

# 误判代价：把异常当成噪声、用常规定律拟合，留出误差随替换强度增长
strengths = np.linspace(0, 2.0, 11)
mse_ignore, mse_detect = [], []
for d in strengths:
    th = theta_std.copy(); th[2] = theta_std[2] + d
    yh = X_held @ th
    # 被动数据不激发被替换维 → 假设者无从察觉异常，沿用常规定律；主动干预 → 准确估计
    th_p = theta_std
    th_a = fit(X_active, X_active @ th)
    mse_ignore.append(float(np.mean((X_held @ th_p - yh) ** 2)))
    mse_detect.append(float(np.mean((X_held @ th_a - yh) ** 2)))
mse_ignore = np.array(mse_ignore); mse_detect = np.array(mse_detect)
assert mse_ignore[-1] > mse_ignore[0] + 1.0 and mse_detect[-1] < 0.01

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout='constrained')
axes[0].bar(['theta_std', 'theta_alien', 'passive fit', 'active fit'],
            [np.linalg.norm(theta_std), np.linalg.norm(theta_alien), err_passive, err_active],
            color=['#999999', '#db753a', '#777777', '#166075'])
axes[0].set(ylabel='Parameter-vector norm / fit error', title='(a) Passive vs interventional ID')
axes[0].grid(alpha=.3, axis='y')
axes[1].plot(strengths, mse_ignore, 'o-', color='#db753a', label='ignore anomaly')
axes[1].plot(strengths, mse_detect, 's--', color='#166075', label='intervene + held-out')
axes[1].set(xlabel='Alien-law strength', ylabel='Held-out MSE', title='(b) Cost of false negative')
axes[1].legend(); axes[1].grid(alpha=.3)

fig.savefig(Path(__file__).with_name('fig_02_04_alienlab_heldout.png'), dpi=150)
print('[OK] fit error passive/active:', round(err_passive, 3), '->', round(err_active, 3))
print('[OK] held-out MSE alien/std:', round(mse_alien, 5), 'vs', round(mse_std, 3))
print('[OK] false-negative cost at max strength:', round(mse_ignore[-1], 3))
