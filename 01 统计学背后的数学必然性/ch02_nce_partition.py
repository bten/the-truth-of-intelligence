# -*- coding: utf-8 -*-
"""NCE（噪声对比估计）：把配分函数不可算的极大似然改写成逻辑回归。

模型 p(x)=exp(G(x;theta))/Z，数据域为 K 个离散点，噪声 U 为均匀分布。
NCE 用二分类器 p(1|x)=sigma(G(x;theta)-gamma) 区分真实样本与噪声样本。
本脚本验证：精确期望下 NCE 的最优解就是真实参数，gamma+log K = log Z；
有限样本下 NCE 与 MLE 给出的分布几乎一致。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42)

K = 60
x = np.arange(K, dtype=float)
theta_true = np.array([0.5, 0.02])          # G(x)=a*x-b*x^2
U = np.full(K, 1.0 / K)


def energy(theta):
    return theta[0] * x - theta[1] * x ** 2


def dist(theta):
    g = energy(theta)
    g = g - g.max()
    e = np.exp(g)
    return e / e.sum()


def log_partition(theta):
    g = energy(theta)
    m = g.max()
    return m + np.log(np.exp(g - m).sum())


p_true = dist(theta_true)
logZ_true = log_partition(theta_true)


def num_hess(fun, p, eps=1e-5):
    n = len(p)
    H = np.zeros((n, n))
    for i in range(n):
        pp = p.copy(); pp[i] += eps
        pm = p.copy(); pm[i] -= eps
        H[:, i] = (fun(pp)[1] - fun(pm)[1]) / (2 * eps)
    return 0.5 * (H + H.T)


def newton(fun, p0, iters=40):
    p = p0.astype(float).copy()
    hist = []
    for _ in range(iters):
        loss, g = fun(p)
        hist.append(loss)
        H = num_hess(fun, p)
        step = np.linalg.solve(H + 1e-12 * np.eye(len(p)), g)
        t = 1.0
        while t > 1e-6 and fun(p - t * step)[0] > loss:
            t *= 0.5
        p = p - t * step
    hist.append(fun(p)[0])
    return p, np.array(hist)


def nce_fun(ppos):
    """NCE 目标：-E_pos log sigma(G-gamma) - E_U log(1-sigma(G-gamma))."""
    def f(params):
        theta = params[:2]
        gamma = params[2]
        z = energy(theta) - gamma
        sig = 1.0 / (1.0 + np.exp(-z))
        loss = -np.sum(ppos * np.log(sig + 1e-300)) - np.sum(U * np.log(1 - sig + 1e-300))
        dz = -ppos + (ppos + U) * sig          # dLoss/dz
        grad = np.array([np.sum(dz * x), -np.sum(dz * x ** 2), -np.sum(dz)])
        return loss, grad
    return f


def mle_fun(ppos):
    def f(theta):
        p = dist(theta)
        loss = -np.sum(ppos * np.log(p + 1e-300))
        g = energy(theta)
        grad = -(ppos - p) @ np.stack([x, -x ** 2], axis=1)
        return loss, grad
    return f


# 1) 精确期望下的 NCE
params_nce, hist_nce = newton(nce_fun(p_true), np.array([0.1, 0.005, 1.0]))
theta_nce = params_nce[:2]
gamma_nce = params_nce[2]
p_nce = dist(theta_nce)

err_theta = np.max(np.abs(theta_nce - theta_true))
err_logz = abs(gamma_nce + np.log(K) - logZ_true)
loss_gap = nce_fun(p_true)(params_nce)[0] - nce_fun(p_true)(
    np.array([theta_true[0], theta_true[1], logZ_true - np.log(K)]))[0]
logistic_gap = np.max(np.abs(1 / (1 + np.exp(-(energy(theta_nce) - gamma_nce)))
                             - p_true / (p_true + U)))

# 2) 有限样本：NCE vs MLE
n = 20000
samples = np.random.choice(K, size=n, p=p_true)
p_emp = np.bincount(samples, minlength=K) / n

params_nce_emp, _ = newton(nce_fun(p_emp), np.array([0.1, 0.005, 1.0]))
theta_nce_emp = params_nce_emp[:2]
theta_mle_emp, _ = newton(mle_fun(p_emp), np.array([0.1, 0.005]))
p_nce_emp = dist(theta_nce_emp)
p_mle_emp = dist(theta_mle_emp)
tv_nce_mle = 0.5 * np.sum(np.abs(p_nce_emp - p_mle_emp))
err_nce_emp = np.max(np.abs(theta_nce_emp - theta_true))
err_mle_emp = np.max(np.abs(theta_mle_emp - theta_true))
tv_nce_true = 0.5 * np.sum(np.abs(p_nce_emp - p_true))
tv_mle_true = 0.5 * np.sum(np.abs(p_mle_emp - p_true))

# 3) 矩匹配：最优处 E_p[x] 与 E_model[x] 相同
mean_p = np.sum(x * p_true)
mean_model = np.sum(x * p_nce)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].plot(x, p_true, "k-", lw=2, label="true p(x)")
axes[0].plot(x, p_nce, "r--", lw=1.8, label="NCE (exact)")
axes[0].plot(x, p_nce_emp, "b:", lw=1.8, label="NCE (n=20000)")
axes[0].plot(x, p_mle_emp, "g-.", lw=1.2, label="MLE (n=20000)")
axes[0].set_title("density recovery")
axes[0].set_xlabel("x"); axes[0].set_ylabel("p(x)")
axes[0].legend(fontsize=8)

z = energy(theta_nce) - gamma_nce
sig = 1 / (1 + np.exp(-z))
axes[1].plot(x, sig, "r-", lw=2, label=r"$\sigma(G-\gamma)$")
axes[1].plot(x, p_true / (p_true + U), "k--", lw=1.5, label=r"$p/(p+U)$")
axes[1].set_title("logistic classifier matches Bayes rule")
axes[1].set_xlabel("x")
axes[1].legend(fontsize=8)

axes[2].semilogy(np.arange(len(hist_nce)), np.maximum(hist_nce - hist_nce[-1], 1e-16), "o-")
axes[2].set_title("Newton convergence of NCE loss")
axes[2].set_xlabel("iteration"); axes[2].set_ylabel("loss - optimum")

plt.tight_layout()
plt.savefig("fig_01_02_nce.png", dpi=150, bbox_inches="tight")
plt.close()

print("K =", K)
print("logZ_true = %.12f" % logZ_true)
print("theta_nce =", np.round(theta_nce, 10), " theta_true =", theta_true)
print("max |theta_nce - theta_true| = %.3e" % err_theta)
print("gamma_nce = %.12f" % gamma_nce)
print("gamma_nce + log K = %.12f, |.-logZ| = %.3e" % (gamma_nce + np.log(K), err_logz))
print("NCE loss gap vs truth = %.3e" % loss_gap)
print("max |sigma(G-gamma) - p/(p+U)| = %.3e" % logistic_gap)
print("E_p[x] = %.10f, E_model[x] = %.10f, diff = %.3e" % (mean_p, mean_model, abs(mean_p - mean_model)))
print("finite sample: theta_nce_emp =", np.round(theta_nce_emp, 8))
print("finite sample: theta_mle_emp =", np.round(theta_mle_emp, 8))
print("finite sample: err NCE = %.3e, err MLE = %.3e" % (err_nce_emp, err_mle_emp))
print("TV(NCE, MLE) = %.6f, TV(NCE,true) = %.6f, TV(MLE,true) = %.6f"
      % (tv_nce_mle, tv_nce_true, tv_mle_true))
