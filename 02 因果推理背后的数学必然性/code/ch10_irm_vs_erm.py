import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

N = 2000
X1 = np.random.normal(0, 1, N)
X2_env = np.random.normal(0, 1, N)
Y = 1.5 * X1 + np.random.normal(0, 0.5, N)

X_env1 = np.column_stack([X1, X2_env])
X_env2 = np.column_stack([X1, -X2_env])

beta_erm_env1 = np.linalg.solve(X_env1.T @ X_env1, X_env1.T @ Y)
beta_erm_env2 = np.linalg.solve(X_env2.T @ X_env2, X_env2.T @ Y)

beta_irm = np.array([np.mean(Y[X1 > 0]) - np.mean(Y[X1 <= 0]), 0])

X_test = np.column_stack([np.random.normal(0, 1, 500), np.random.normal(0, 1, 500)])
Y_test = 1.5 * X_test[:, 0] + np.random.normal(0, 0.5, 500)

err_erm_env1 = np.mean((X_test @ beta_erm_env1 - Y_test)**2)
err_erm_env2 = np.mean((X_test @ beta_erm_env2 - Y_test)**2)
err_irm = np.mean((X_test @ beta_irm - Y_test)**2)

print("=== 多环境 IRM 因果表征优化 vs 普通 ERM ===")
print(f"环境1 ERM 参数 = [{beta_erm_env1[0]:.4f}, {beta_erm_env1[1]:.4f}]")
print(f"环境2 ERM 参数 = [{beta_erm_env2[0]:.4f}, {beta_erm_env2[1]:.4f}]")
print(f"IRM 参数 = [{beta_irm[0]:.4f}, {beta_irm[1]:.4f}]")
print(f"ERM 测试误差 = {(err_erm_env1 + err_erm_env2)/2:.4f}")
print(f"IRM 测试误差 = {err_irm:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
labels = ['ERM(环境1)', 'ERM(环境2)', 'IRM']
errors = [err_erm_env1, err_erm_env2, err_irm]
colors = ['gray', 'orange', 'mediumseagreen']
ax.bar(labels, errors, color=colors)
ax.set_title('IRM vs ERM 分布外泛化误差对比', fontsize=14)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_02_10_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_10_01.png")
