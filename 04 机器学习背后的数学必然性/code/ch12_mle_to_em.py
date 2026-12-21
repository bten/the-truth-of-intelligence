# -*- coding: utf-8 -*-
"""从最大似然到 EM：把对数里的求和拆成一个可优化的下界。

    log p(x) = log sum_z p(x,z) >= E_q[log p(x,z) - log q(z)] = ELBO(q, theta)
    q(z) = p(z|x, theta_old) 时取等号（Jensen 取等），此时 gap = KL(q || p(z|x))
本脚本用对角协方差 GMM 逐轮执行 E/M，核对：每轮对数似然单调不减、
E 步后 ELBO 与 log p(x) 之差数值为 0、均匀 q 的下界缺口等于 KL。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(21)

# 三个二维高斯簇
N, K = 400, 3
true_mu = np.array([[-2.0, -1.0], [2.0, 0.5], [0.0, 2.5]])
true_var = np.array([0.45, 0.55, 0.35])
Z_true = np.random.randint(0, K, size=N)
X = true_mu[Z_true] + np.random.randn(N, 2) * np.sqrt(true_var[Z_true])[:, None]

pi = np.full(K, 1.0 / K)
mu = X[np.random.choice(N, K, replace=False)].copy()
var = np.full((K, 2), 1.0)


def log_gauss(X, mu, var):
    """返回 (N,K) 的对数密度，var 为 (K,2) 对角方差。"""
    return -0.5 * (np.sum(np.log(2 * np.pi * var), axis=1)[None, :]
                   + np.sum((X[:, None, :] - mu[None, :, :]) ** 2 / var[None, :, :], axis=2))


def logsumexp(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def elbo(X, pi, mu, var, q):
    """q: (N,K) 责任度。返回平均每样本 ELBO。"""
    lg = log_gauss(X, mu, var)
    joint = np.log(pi)[None, :] + lg
    return np.mean(np.sum(q * (joint - np.log(q)), axis=1))


def kl_gap(X, pi, mu, var, q):
    """sum_z q log(q/p(z|x)) 的平均，非负。"""
    lg = log_gauss(X, mu, var)
    logpost = np.log(pi)[None, :] + lg
    logpost = logpost - logsumexp(logpost, axis=1)[:, None]
    return np.mean(np.sum(q * (np.log(q) - logpost), axis=1))


hist_loglik, hist_elbo_post, hist_elbo_unif, hist_gap_unif = [], [], [], []
iters = 80
for it in range(iters):
    # E 步：q = 真实后验
    lg = log_gauss(X, mu, var)
    logpost = np.log(pi)[None, :] + lg
    loglik = logsumexp(logpost, axis=1)
    q = np.exp(logpost - loglik[:, None])
    ll = np.mean(loglik)
    # M 步
    Nk = q.sum(axis=0)
    pi_new = Nk / N
    mu_new = (q.T @ X) / Nk[:, None]
    var_new = np.stack([(q[:, k][:, None] * (X - mu_new[k]) ** 2).sum(axis=0) / Nk[k]
                        for k in range(K)])
    # 记录：M 步之前的参数下，ELBO(q) 应等于 loglik；均匀 q 的缺口应等于 KL
    hist_loglik.append(ll)
    hist_elbo_post.append(elbo(X, pi, mu, var, q))
    qu = np.full((N, K), 1.0 / K)
    hist_elbo_unif.append(elbo(X, pi, mu, var, qu))
    hist_gap_unif.append(kl_gap(X, pi, mu, var, qu))
    pi, mu, var = pi_new, mu_new, var_new

hist_loglik = np.array(hist_loglik)
hist_elbo_post = np.array(hist_elbo_post)
hist_elbo_unif = np.array(hist_elbo_unif)
hist_gap_unif = np.array(hist_gap_unif)

increments = np.diff(hist_loglik)
eq_err = np.max(np.abs(hist_elbo_post - hist_loglik))
gap_vs_kl = np.max(np.abs((hist_loglik - hist_elbo_unif) - hist_gap_unif))

fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))
axes[0].plot(hist_loglik, "o-", ms=3)
axes[0].set_xlabel("iteration"); axes[0].set_ylabel("mean log-likelihood")
axes[0].set_title("EM log-likelihood is non-decreasing")

axes[1].plot(hist_loglik, label=r"$\log p(x)$", lw=2)
axes[1].plot(hist_elbo_post, "--", label="ELBO, q = posterior")
axes[1].plot(hist_elbo_unif, ":", label="ELBO, q = uniform")
axes[1].set_xlabel("iteration"); axes[1].set_ylabel("nats per sample")
axes[1].set_title("ELBO is tight only at true posterior"); axes[1].legend(fontsize=8)

axes[2].plot(hist_loglik - hist_elbo_unif, "o-", ms=3, label=r"$\log p(x)-$ELBO(uniform)")
axes[2].plot(hist_gap_unif, "x--", ms=4, label=r"$KL(q_{unif}\|p(z|x))$")
axes[2].set_xlabel("iteration"); axes[2].set_ylabel("nats")
axes[2].set_title("loose bound gap equals a KL"); axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_04_12_mle_to_em.png", dpi=150, bbox_inches="tight")
plt.close()

print("N = %d, K = %d, iterations = %d" % (N, K, iters))
print("log-likelihood: first = %.9f, last = %.9f" % (hist_loglik[0], hist_loglik[-1]))
print("min increment over all M steps = %.3e (must be >= 0)" % increments.min())
print("max |ELBO(q=posterior) - log p(x)| = %.3e" % eq_err)
print("max |(logp - ELBO_uniform) - KL(q_uniform||posterior)| = %.3e" % gap_vs_kl)
print("last ELBO gap for uniform q = %.6f, KL = %.6f" % (hist_loglik[-1] - hist_elbo_unif[-1], hist_gap_unif[-1]))
print("estimated means = %s" % np.round(mu, 4).tolist())
print("estimated weights = %s" % np.round(pi, 4).tolist())
