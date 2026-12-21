import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

N = 5000
X_pre = np.random.normal(100.0, 30.0, N)
T = np.random.binomial(1, 0.5, N)

true_effect = 5.0
Y_post = 0.9 * X_pre + 10.0 + true_effect * T + np.random.normal(0, 15.0, N)

cov_yx = np.cov(Y_post, X_pre)[0, 1]
var_x = np.var(X_pre)
theta_cuped = cov_yx / var_x
Y_cuped = Y_post - theta_cuped * (X_pre - np.mean(X_pre))

diff_cuped = np.mean(Y_cuped[T == 1]) - np.mean(Y_cuped[T == 0])
var_cuped = np.var(Y_cuped[T == 1])/np.sum(T == 1) + np.var(Y_cuped[T == 0])/np.sum(T == 0)

N_obs = 5000
X1 = np.random.normal(0, 1, N_obs)
X2 = 0.8 * X1 + np.random.normal(0, 0.5, N_obs)
T_obs = np.random.binomial(1, 1/(1+np.exp(-(0.5*X1 + 0.3*X2))), N_obs)
Y_obs = 3.0 * T_obs + 1.5 * X1 + 0.8 * X2 + np.random.normal(0, 1, N_obs)

X_matrix = np.column_stack([X1, X2])

lr = LogisticRegression(random_state=42)
lr.fit(X_matrix, T_obs)
ps = lr.predict_proba(X_matrix)[:, 1]

y_model = Ridge()
y_model.fit(X_matrix, Y_obs)
mu_hat = y_model.predict(X_matrix)

weight_treat = T_obs / ps
weight_control = (1 - T_obs) / (1 - ps)

ipw_est = np.mean(weight_treat * Y_obs) - np.mean(weight_control * Y_obs)

y1_hat = y_model.predict(X_matrix[T_obs == 1])
y0_hat = y_model.predict(X_matrix[T_obs == 0])
dr_est = np.mean(weight_treat * (Y_obs - mu_hat)) + np.mean(y1_hat) - np.mean(y0_hat)

ols_model = Ridge()
ols_model.fit(np.column_stack([T_obs, X1, X2]), Y_obs)
ols_est = ols_model.coef_[0]

print("=== L1 CUPED 方差收缩与 L2 DR 双重鲁棒验证 ===")
print(f"L1 CUPED 均值差 = {diff_cuped:.4f} | 方差 = {var_cuped:.4f}")
print(f"L2 OLS 估计 = {ols_est:.4f}")
print(f"L2 IPW 估计 = {ipw_est:.4f}")
print(f"L2 DR 双重鲁棒估计 = {dr_est:.4f}")
print(f"真实处理效应 = {true_effect}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(Y_post[T==1], bins=50, alpha=0.4, color='gray', label='普通 A/B')
axes[0].hist(Y_cuped[T==1], bins=50, alpha=0.7, color='dodgerblue', label='CUPED')
axes[0].set_title('L1 CUPED 方差收缩效果', fontsize=12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

estimates = [ols_est, ipw_est, dr_est]
labels = ['OLS', 'IPW', '双重鲁棒']
colors = ['gray', 'orange', 'mediumseagreen']
axes[1].bar(labels, estimates, color=colors)
axes[1].axhline(true_effect, color='crimson', ls='--', label='真实效应')
axes[1].set_title('L2 观测数据因果效应估计对比', fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_02_02_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_02_01.png")
