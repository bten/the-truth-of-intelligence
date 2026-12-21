import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

N = 2000
epsilon = np.random.normal(0, 1, N)
Z = np.random.normal(0, 1, N)

true_beta = 2.5
X = 0.8 * Z + 0.6 * epsilon + np.random.normal(0, 0.5, N)
Y = true_beta * X + epsilon + np.random.normal(0, 0.5, N)

ols_model = LinearRegression().fit(X.reshape(-1, 1), Y)
beta_ols = ols_model.coef_[0]

X_hat = LinearRegression().fit(Z.reshape(-1, 1), X).predict(Z.reshape(-1, 1))
beta_2sls = LinearRegression().fit(X_hat.reshape(-1, 1), Y).coef_[0]

print("=== 工具变量与两阶段最小二乘验证 ===")
print(f"真实参数 beta = {true_beta}")
print(f"OLS 估计 beta = {beta_ols:.4f}")
print(f"2SLS 估计 beta = {beta_2sls:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(X, Y, alpha=0.3, color='gray', label='原始数据')
ax.plot(X, ols_model.predict(X.reshape(-1, 1)), color='crimson', lw=2, label=f'OLS 拟合 (beta={beta_ols:.3f})')
ax.plot(X, true_beta * X, color='mediumseagreen', lw=2, label=f'真实关系 (beta={true_beta})')
ax.set_title('内生性下 OLS 偏倚与 2SLS 无偏估计', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_05_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_05_01.png")
