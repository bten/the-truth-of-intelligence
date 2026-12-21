import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

N = 5000
U = np.random.normal(0, 1, N)
X = np.random.binomial(1, 0.5, N)
Y = 2.0 * X + 0.8 * U + np.random.normal(0, 0.5, N)

obs_idx = (X == 0) & (Y < 1.0)
e_X, e_Y = 0, 0.5

u_posterior = U[obs_idx]

X_counter = np.ones(len(u_posterior)) * 1
Y_counter = 2.0 * X_counter + 0.8 * u_posterior + np.random.normal(0, 0.5, len(u_posterior))

cf_prob = np.mean(Y_counter > 1.5)

print("=== Pearl 反事实溯因三步法验证 ===")
print(f"观测事实：X={e_X}, Y={e_Y}")
print(f"反事实概率 P(Y(1)>1.5 | X=0,Y={e_Y}) = {cf_prob:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(u_posterior, bins=30, alpha=0.5, color='gray', label='溯因得到的隐变量后验')
ax.axvline(np.mean(u_posterior), color='crimson', lw=2, label=f'平均隐变量 = {np.mean(u_posterior):.3f}')
ax.set_title('反事实溯因第一步：基于观测事实更新隐变量后验', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_07_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_07_01.png")
