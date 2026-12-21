import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

N = 5000
X_pre = np.random.normal(100.0, 30.0, N)
T = np.random.binomial(1, 0.5, N)

true_effect = 5.0
Y_post = 0.9 * X_pre + 10.0 + true_effect * T + np.random.normal(0, 15.0, N)

diff_plain = np.mean(Y_post[T == 1]) - np.mean(Y_post[T == 0])
var_plain = np.var(Y_post[T == 1])/np.sum(T == 1) + np.var(Y_post[T == 0])/np.sum(T == 0)

cov_yx = np.cov(Y_post, X_pre)[0, 1]
var_x = np.var(X_pre)
theta_cuped = cov_yx / var_x
Y_cuped = Y_post - theta_cuped * (X_pre - np.mean(X_pre))

diff_cuped = np.mean(Y_cuped[T == 1]) - np.mean(Y_cuped[T == 0])
var_cuped = np.var(Y_cuped[T == 1])/np.sum(T == 1) + np.var(Y_cuped[T == 0])/np.sum(T == 0)

print("=== L1 随机对照实验 CUPED 方差收缩验证 ===")
print(f"真实处理效应 = {true_effect}")
print(f"普通 A/B 均值差 = {diff_plain:.4f} | 方差 = {var_plain:.4f}")
print(f"CUPED 修正均值差 = {diff_cuped:.4f} | 方差 = {var_cuped:.4f}")
print(f"方差缩减比例：{(1 - var_cuped/var_plain)*100:.1f}%")

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(Y_post[T==1], bins=50, alpha=0.4, color='gray', label='普通 A/B 测试')
ax.hist(Y_cuped[T==1], bins=50, alpha=0.7, color='dodgerblue', label='CUPED 修正')
ax.axvline(np.mean(Y_post[T==1]), color='k', ls='--', lw=2)
ax.set_title('L1 随机实验：CUPED 正交投影削去历史方差', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_01_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_01_01.png")
