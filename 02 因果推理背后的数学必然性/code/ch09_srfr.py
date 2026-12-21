import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

N = 3000
X1 = np.random.normal(0, 1, N)
X2 = 2.0 * X1 + np.random.normal(0, 0.5, N)
Y = 1.5 * X1 + np.random.normal(0, 0.5, N)

X = np.column_stack([X1, X2])
w_ols = np.linalg.solve(X.T @ X, X.T @ Y)

w = np.ones(N) / N
lr = 0.1
for _ in range(500):
    w_normalized = w / np.sum(w)
    cov_matrix = (X * w_normalized[:, None]).T @ X / np.sum(w_normalized)
    mean_x = np.sum(X * w_normalized[:, None], axis=0) / np.sum(w_normalized)
    corr_loss = np.sum(np.abs(cov_matrix - np.outer(mean_x, mean_x)))
    grad_w = np.zeros(N)
    for j in range(2):
        for k in range(2):
            if j != k:
                grad_w += 2 * (X[:, j] * X[:, k] - mean_x[j] * mean_x[k])
    w -= lr * grad_w
    w = np.clip(w, 0.001, None)

w_final = w / np.sum(w)
X_weighted = X * w_final[:, None]
w_srfr = np.linalg.solve(X_weighted.T @ X, X_weighted.T @ Y)

print("=== 样本重加权全局去相关（SRFR）验证 ===")
print(f"OLS 权重 = [{w_ols[0]:.4f}, {w_ols[1]:.4f}]")
print(f"SRFR 权重 = [{w_srfr[0]:.4f}, {w_srfr[1]:.4f}]")

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(X1, X2, alpha=0.3, color='gray', label='原始数据')
ax.scatter(X1, X2, alpha=0.3, color='dodgerblue', s=w_final * 10000, label='SRFR加权')
ax.set_title('SRFR 样本重加权：消解特征间伪关联', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_09_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_09_01.png")
