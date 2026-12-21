import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)
N_obs, p_dim = 10, 2
X_mat = np.random.normal(0, 2, (N_obs, p_dim))
y_vec = np.random.normal(5, 3, N_obs)

XtX_inv = np.linalg.inv(X_mat.T @ X_mat)
H_mat = X_mat @ XtX_inv @ X_mat.T

y_hat = H_mat @ y_vec
residuals = y_vec - y_hat

print("=== OLS 几何投影正交验证 ===")
print(f"1. 幂等性检验 || H^2 - H ||: {np.linalg.norm(H_mat @ H_mat - H_mat):.1e}")
print(f"2. 对称性检验 || H^T - H ||: {np.linalg.norm(H_mat.T - H_mat):.1e}")
print(f"3. 正交垂直度 || X^T * e ||: {np.linalg.norm(X_mat.T @ residuals):.1e} (绝对垂直正交!)")

N_sims = 20000
true_beta = np.array([2.5, -1.8])
sigma_noise = 2.0

ols_estimates = []
D_mat = np.zeros((2, N_obs))
D_mat[0, :] = residuals / np.linalg.norm(residuals)**2 * 0.5

competitor_estimates = []

for _ in range(N_sims):
    eps = np.random.normal(0, sigma_noise, N_obs)
    y_sim = X_mat @ true_beta + eps

    b_ols = XtX_inv @ X_mat.T @ y_sim
    ols_estimates.append(b_ols)

    b_comp = (XtX_inv @ X_mat.T + D_mat) @ y_sim
    competitor_estimates.append(b_comp)

ols_arr = np.array(ols_estimates)
comp_arr = np.array(competitor_estimates)

var_ols_x1 = np.var(ols_arr[:, 0])
var_comp_x1 = np.var(comp_arr[:, 0])

print(f"\n估计量 beta_1 方差对决：")
print(f"OLS 估计量实测方差 = {var_ols_x1:.4f}")
print(f"竞争线性无偏估计量实测方差 = {var_comp_x1:.4f} (显著膨胀劣化)")

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.hist(ols_arr[:, 0], bins=80, density=True, alpha=0.6, color='dodgerblue', label=f'OLS 估计分布 (Var={var_ols_x1:.3f})')
ax.hist(comp_arr[:, 0], bins=80, density=True, alpha=0.5, color='orange', label=f'其他线性无偏估计 (Var={var_comp_x1:.3f})')
ax.axvline(true_beta[0], color='r', ls='--', lw=2.5, label=f'真实参数 beta_1={true_beta[0]}')
ax.set_title('Gauss-Markov BLUE 定理验证：OLS 具备极微窄收缩分布方差', fontsize=13)
ax.set_xlabel('回归系数 beta_1 估计值', fontsize=11)
ax.set_ylabel('采样概率密度 Density', fontsize=11)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_01_07_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_07_01.png")