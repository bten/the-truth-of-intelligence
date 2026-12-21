import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

T = 10
N_control = 5
X_treated_pre = np.array([80, 82, 85, 83, 84])
X_control_pre = np.array([[75, 77, 76, 78, 79],
                          [85, 83, 84, 82, 81],
                          [70, 72, 73, 71, 74],
                          [90, 88, 89, 87, 86],
                          [65, 67, 68, 66, 69]])

def scm_objective(w, X_treated, X_control):
    X_synth = X_control.T @ w
    return np.sum((X_treated - X_synth)**2)

constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
bounds = [(0, 1)] * N_control
w0 = np.ones(N_control) / N_control

result = minimize(scm_objective, w0, args=(X_treated_pre, X_control_pre),
                  method='SLSQP', bounds=bounds, constraints=constraints)
w_opt = result.x

X_synth_pre = X_control_pre.T @ w_opt

tau = 0.5
X_treated_post = X_treated_pre[-1] + tau * np.arange(1, T - len(X_treated_pre) + 1) + np.random.normal(0, 2, T - len(X_treated_pre))
X_synth_post = X_synth_pre[-1] + np.random.normal(0, 2, T - len(X_treated_pre))

X_treated_full = np.concatenate([X_treated_pre, X_treated_post])
X_synth_full = np.concatenate([X_synth_pre, X_synth_post])

print("=== 合成控制法（SCM）凸规划优化 ===")
print(f"最优权重 = {w_opt}")
print(f"干预前均方误差 = {result.fun:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(np.arange(1, T+1), X_treated_full, color='crimson', lw=2, label='处理组')
ax.plot(np.arange(1, T+1), X_synth_full, color='mediumseagreen', lw=2, label='合成对照组')
ax.axvline(len(X_treated_pre), color='gray', ls='--', label='干预时间点')
ax.fill_between(np.arange(len(X_treated_pre)+1, T+1), X_treated_full[len(X_treated_pre):], 
                X_synth_full[len(X_treated_pre):], alpha=0.2, color='crimson', label='因果效应')
ax.set_title('SCM 合成控制法因果分流', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_06_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_02_06_01.png")
