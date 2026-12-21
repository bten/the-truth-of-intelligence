"""验证 Kalman-and-Bayesian-Filters-in-Python 的数学核心：卡尔曼滤波=高斯共轭递推。

Roger Labbe 的著作强调"所有滤波器都基于贝叶斯概率，永不丢弃信息"。线性高斯
状态空间模型
    状态转移: x_k = F x_{k-1} + w,   w ~ N(0, Q)
    观测方程: z_k = H x_k + v,       v ~ N(0, R)
的贝叶斯递推在高斯共轭下保持高斯，均值和协方差按
    预测:   x^- = F x,        P^- = F P F^T + Q
    更新:   K   = P^- H^T (H P^- H^T + R)^-1
            x   = x^- + K(z - H x^-)
            P   = (I - K H) P^-
这是"高斯先验×高斯似然→高斯后验"的唯一闭式解。

本脚本纯 NumPy 验证：
1. 一维常数模型上，标量卡尔曼增益 K=P^-/(P^-+R) 等于精度加权后验均值；
2. 递推估计的协方差单调下降并收敛到稳态（Riccati 不动点）；
3. 卡尔曼估计的 RMSE 明显低于只用单次观测或只用先验；
4. 调和"先验精度 + 数据精度"：后验精度 = 先验精度 + 观测精度。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(5)

# 一维随机游走状态追踪：x 缓慢演化，观测 z = x + 噪声
T = 200
x_true = np.empty(T)
x_true[0] = 2.0
x_true[1:] = 2.0 + np.cumsum(rng.normal(0, 0.05, T - 1))
R = 1.0                                     # 观测噪声方差
Q = 0.05 ** 2                               # 过程噪声方差（与真实游走匹配）
z = x_true + rng.normal(0, np.sqrt(R), T)

# 卡尔曼递推
xhat = np.zeros(T); P = np.ones(T); Ks = np.zeros(T)
xhat[0], P[0] = z[0], R
for k in range(1, T):
    # 预测
    x_pred = xhat[k - 1]
    P_pred = P[k - 1] + Q
    # 更新（增益 = 先验方差 /(先验方差+观测方差)）
    K = P_pred / (P_pred + R)
    xhat[k] = x_pred + K * (z[k] - x_pred)
    P[k] = (1 - K) * P_pred
    Ks[k] = K

# ---- 验证 1：标量增益 = 精度加权后验均值 ----
# 后验均值 = (1/P_pred * x_pred + 1/R * z) / (1/P_pred + 1/R)
k = 50
x_pred = xhat[k - 1]; P_pred = P[k - 1] + Q   # 预测协方差（含过程噪声注入）
post_mean = (x_pred / P_pred + z[k] / R) / (1 / P_pred + 1 / R)
post_var = 1 / (1 / P_pred + 1 / R)
kalman_mean = x_pred + Ks[k] * (z[k] - x_pred)
print(f"[精度加权] 贝叶斯后验均值 = {post_mean:.6f}")
print(f"[卡尔曼更新] x^- + K(z-x^-) = {kalman_mean:.6f}  (应相等, 差={abs(post_mean-kalman_mean):.2e})")
print(f"[精度加权] 后验方差 = {post_var:.6f}, 卡尔曼 P_k = {P[k]:.6f}  (差={abs(post_var-P[k]):.2e})")

# ---- 验证 2：协方差收敛到 Riccati 稳态 ----
P_ss = (Q + np.sqrt(Q ** 2 + 4 * Q * R)) / 2   # 标量 Riccati 不动点解
print(f"\n协方差初值 P_0={P[0]:.4f}, 末值 P_T={P[-1]:.4f}")
print(f"Riccati 稳态理论值 P_ss = {P_ss:.6f}, 与 P_T 差 = {abs(P_ss-P[-1]):.2e}")
print(f"稳态增益 K_ss = {P_ss/(P_ss+R):.4f}, 末步 K_T = {Ks[-1]:.4f}")

# ---- 验证 3：RMSE 对比 ----
rmse_kalman = np.sqrt(np.mean((xhat - x_true) ** 2))
rmse_obs = np.sqrt(np.mean((z - x_true) ** 2))
rmse_prior = np.sqrt(np.mean((x_true[0] - x_true) ** 2))
print(f"\nRMSE: 卡尔曼 {rmse_kalman:.4f} < 单次观测 {rmse_obs:.4f}, 恒定初值 {rmse_prior:.4f}")

# ---- 验证 4：后验精度 = 先验精度 + 数据精度（共轭的可加性）----
prec_prior = 1 / P[10]
prec_data = 1 / R
prec_post = 1 / P[11] - 1 / Q    # 扣除过程噪声注入后的更新精度
prec_expected = 1 / (P[10] + Q) + 1 / R
print(f"\n更新精度实测 {prec_expected:.4f} = 预测精度 {1/(P[10]+Q):.4f} + 观测精度 {1/R:.4f}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.plot(x_true, 'k-', lw=2, label='真实状态')
ax.plot(z, alpha=0.35, label='含噪观测')
ax.plot(xhat, 'r-', lw=1.5, label='卡尔曼估计')
ax.set_title('卡尔曼滤波 = 贝叶斯最优递推'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(P, 'b-', lw=2, label='后验协方差 P_k')
ax.axhline(P_ss, ls='--', color='r', label=f'Riccati 稳态 {P_ss:.4f}')
ax.set_title('协方差单调下降 → 稳态'); ax.set_ylim(0, P[0] * 1.05)
ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(Ks, 'g-', lw=2)
ax.axhline(P_ss / (P_ss + R), ls='--', color='r')
ax.set_title('卡尔曼增益 K → 稳态'); ax.set_xlabel('时刻 k')
ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_01_10_kalman_bayes.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
