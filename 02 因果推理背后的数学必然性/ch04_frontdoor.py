import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

N = 5000
U = np.random.normal(0, 1, N)

X = np.random.binomial(1, 1/(1+np.exp(-U)))
M = 2.0 * X + 0.5 * U + np.random.normal(0, 0.5, N)
Y = 3.0 * M + 0.8 * U + np.random.normal(0, 0.5, N)

P_M1 = np.mean(M[X == 1])
P_M0 = np.mean(M[X == 0])

P_Y1_M1 = np.mean(Y[(X == 1) & (M > np.median(M))])
P_Y0_M1 = np.mean(Y[(X == 0) & (M > np.median(M))])
P_Y1_M0 = np.mean(Y[(X == 1) & (M <= np.median(M))])
P_Y0_M0 = np.mean(Y[(X == 0) & (M <= np.median(M))])

frontdoor_ate = P_M1 * (P_Y1_M1 - P_Y0_M1) + P_M0 * (P_Y1_M0 - P_Y0_M0)

print("=== 前门准则跨越不可观测隐混杂 U ===")
print(f"X->M 因果效应 = {P_M1 - P_M0:.4f}")
print(f"M->Y 因果效应（M=1时）= {P_Y1_M1 - P_Y0_M1:.4f}")
print(f"M->Y 因果效应（M=0时）= {P_Y1_M0 - P_Y0_M0:.4f}")
print(f"前门准则估计 ATE = {frontdoor_ate:.4f}")
print(f"真实 ATE = 6.0")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(X, M, alpha=0.3, color='gray')
axes[0].axhline(P_M1, color='crimson', ls='--', label='X=1时M均值')
axes[0].axhline(P_M0, color='mediumseagreen', ls='--', label='X=0时M均值')
axes[0].set_title('X->M 因果效应', fontsize=12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].scatter(M, Y, alpha=0.3, color='gray')
axes[1].axvline(np.median(M), color='crimson', ls='--', label='M中位数')
axes[1].set_title('M->Y 因果效应', fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_04_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_04_01.png")
