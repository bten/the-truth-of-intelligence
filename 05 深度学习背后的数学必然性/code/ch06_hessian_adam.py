"""
从 Hessian 近似看自适应学习率优化器：Adam 的 sqrt(v) 为何是 Hessian
参考：苏剑林《从Hessian近似看自适应学习率优化器》
      https://spaces.ac.cn/archives/10588

最优附近：g≈H(θ-θ*), θ-θ*~N(0,σ²I) ⇒ E[gg^T]≈σ²H² ⇒ H≈sqrt(E[g²])/σ。
Gauss-Newton：g≈J^T r, r~N(0,σ²) ⇒ E[gg^T]≈σ²JJ^T=σ²H（少一个平方根）。
本脚本数值核验这两种估计的差别。
运行：python ch06_hessian_adam.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(41)
sigma = 0.2

# ---------- 1) 最优附近的对角 Hessian ----------
h = np.logspace(-1, 1, 50)                      # 真实 Hessian 对角元
theta_star = rng.standard_normal(50)
samples = 40000
theta = theta_star + sigma * rng.standard_normal((samples, 50))
g = (theta - theta_star) * h                    # g_i = h_i (θ_i-θ*_i)
est_sqrt = np.sqrt(np.mean(g**2, axis=0)) / sigma
err_sqrt = np.linalg.norm(est_sqrt - h) / np.linalg.norm(h)
print("最优附近：sqrt(E[g^2])/σ 估计 H 的相对误差 %.3e" % err_sqrt)

# Adam 的 v 只是把平均换成 EMA；用同一批样本模拟 β2=0.999
v = np.zeros(50)
for gt in g:
    v = 0.999 * v + 0.001 * gt**2
est_ema = np.sqrt(v / (1 - 0.999**samples)) / sigma
err_ema = np.linalg.norm(est_ema - h) / np.linalg.norm(h)
print("Adam 的 sqrt(v)/σ（β2=0.999）相对误差 %.3e" % err_ema)

# ---------- 2) Gauss-Newton：梯度外积直接估计 H ----------
N, d = 2000, 50
scale = np.logspace(-1, 1, d)
J = rng.standard_normal((N, d)) * scale
H = J.T @ J / N
r = sigma * rng.standard_normal((N, 6000))
g_gn = J.T @ r / np.sqrt(N)                     # E[g g^T] = σ² H
est_outer = np.mean(g_gn**2, axis=1) / sigma**2
est_sqrt_gn = np.sqrt(est_outer)
err_outer = np.linalg.norm(est_outer - np.diag(H)) / np.linalg.norm(np.diag(H))
err_sqrt_gn = np.linalg.norm(est_sqrt_gn - np.diag(H)) / np.linalg.norm(np.diag(H))
print("Gauss-Newton：E[g^2]/σ² 估计 H 的相对误差 %.3e" % err_outer)
print("Gauss-Newton：sqrt(E[g^2])/σ 估计 H 的相对误差 %.3e（差一个平方根）" % err_sqrt_gn)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.loglog(h, est_sqrt, "o", ms=4, label="sqrt(E[g^2])/sigma")
ax.loglog(h, h, "--", color="gray", label="true H_ii")
ax.set_xlabel("true Hessian diagonal")
ax.set_ylabel("estimate")
ax.set_title("Near optimum: sqrt of second moment recovers H")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.bar(["outer product", "sqrt(outer)"], [err_outer, err_sqrt_gn],
       color=["#55A868", "#C44E52"])
ax.set_yscale("log")
ax.set_ylabel("relative error vs H")
ax.set_title("Gauss-Newton: the square root is the wrong operation")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("fig_05_06_hessian_adam.png", dpi=150)
print("图已保存：fig_05_06_hessian_adam.png")
