"""Gradient descent and EM: the same majorize-minimize template (spaces 4277)

Both algorithms replace the objective at the current point by a surrogate
that touches it (same value, same gradient) and is easy to minimise:

    GD : g(x) = f(x_n) + f'(x_n)(x-x_n) + (x-x_n)^2/(2h)
    EM : Q(th|th_n) = sum_n sum_k r_nk [log pi_k + log N(x_n|mu_k, sigma)]

The script checks:
  1) the quadratic majorizer dominates x^4 and reproduces the GD step;
  2) EM and GD on the same Gaussian-mixture likelihood reach the same
     optimum, with EM monotone and fewer iterations;
  3) grad Q(th_n|th_n) = grad L(th_n) (first-order contact);
  4) the ELBO gap is a KL that vanishes exactly at th = th_n;
  5) the soft-to-hard limit of K-means as the temperature M grows.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20260822)
HERE = os.path.dirname(os.path.abspath(__file__))
LOG2PI = np.log(2 * np.pi)

# ----------------------------------------------------------------------
# 1) quadratic majorizer of f(x) = x^4
# ----------------------------------------------------------------------
f = lambda x: x ** 4
df = lambda x: 4 * x ** 3

x0, h = 1.5, 1.0 / 30.0
g = lambda x: f(x0) + df(x0) * (x - x0) + (x - x0) ** 2 / (2 * h)
xs = np.linspace(0.0, 1.5, 2001)
gap = g(xs) - f(xs)
x_gd = x0 - h * df(x0)
x_newton = x0 - df(x0) / (12 * x0 ** 2)
eps_d = 1e-6
d_g = (g(x0 + eps_d) - g(x0 - eps_d)) / (2 * eps_d)
print("== quadratic majorizer of x^4 ==")
print("min (g - f) on [0,1.5] = %.3e" % gap.min())
print("g(x0)-f(x0)=%.3e  g'(x0)-f'(x0)=%.3e" % (g(x0) - f(x0), d_g - df(x0)))
print("GD step     x1 = %.6f  (h*f'(x0)=%.6f)" % (x_gd, h * df(x0)))
print("Newton step x1 = %.6f" % x_newton)
print("f(x0)=%.6f  f(x_GD)=%.6f  f(x_Newton)=%.6f"
      % (f(x0), f(x_gd), f(x_newton)))

# ----------------------------------------------------------------------
# 2) GMM: EM vs GD on the means
# ----------------------------------------------------------------------
K, sigma, N = 3, 0.7, 400
pi = np.array([0.3, 0.4, 0.3])
mu_true = np.array([-2.0, 0.2, 2.5])
z = rng.choice(K, size=N, p=pi)
x = mu_true[z] + sigma * rng.normal(size=N)


def logpdf(x, mu):
    return -0.5 * ((x - mu) / sigma) ** 2 - np.log(sigma) - 0.5 * LOG2PI


def resp(mu):
    lp = np.log(pi)[None, :] + logpdf(x[:, None], mu[None, :])
    lp -= lp.max(axis=1, keepdims=True)
    w = np.exp(lp)
    return w / w.sum(axis=1, keepdims=True)


def loglik(mu):
    lp = np.log(pi)[None, :] + logpdf(x[:, None], mu[None, :])
    m = lp.max(axis=1, keepdims=True)
    return np.sum(m[:, 0] + np.log(np.exp(lp - m).sum(axis=1)))


mu_em = np.array([-1.5, 0.5, 1.5])
mu_gd = mu_em.copy()
ll_em, ll_gd = [loglik(mu_em)], [loglik(mu_gd)]
eta = 0.5 * sigma ** 2 / (N / K)

for _ in range(500):
    r = resp(mu_em)
    mu_em = (r * x[:, None]).sum(axis=0) / r.sum(axis=0)
    ll_em.append(loglik(mu_em))
    if abs(ll_em[-1] - ll_em[-2]) < 1e-12:
        break
for _ in range(5000):
    r = resp(mu_gd)
    grad = (r * (x[:, None] - mu_gd[None, :])).sum(axis=0) / sigma ** 2
    mu_gd = mu_gd + eta * grad
    ll_gd.append(loglik(mu_gd))
    if abs(ll_gd[-1] - ll_gd[-2]) < 1e-12:
        break

print("\n== GMM: EM vs GD ==")
print("EM: %d iters, loglik=%.10f, min delta=%.3e"
      % (len(ll_em) - 1, ll_em[-1], np.min(np.diff(ll_em))))
print("GD: %d iters, loglik=%.10f, min delta=%.3e, negative steps=%d"
      % (len(ll_gd) - 1, ll_gd[-1], np.min(np.diff(ll_gd)),
         np.sum(np.diff(ll_gd) < 0)))
print("max |mu_EM - mu_GD| = %.3e" % np.max(np.abs(mu_em - mu_gd)))
print("mu_EM =", np.array2string(mu_em, precision=6))

# GD with an oversized step: monotonicity is lost
mu_bad = np.array([-1.5, 0.5, 1.5])
ll_bad = [loglik(mu_bad)]
for _ in range(200):
    r = resp(mu_bad)
    grad = (r * (x[:, None] - mu_bad[None, :])).sum(axis=0) / sigma ** 2
    mu_bad = mu_bad + 6 * eta * grad
    ll_bad.append(loglik(mu_bad))
print("GD with 6*eta: negative steps=%d / 200"
      % np.sum(np.diff(ll_bad) < 0))

# ----------------------------------------------------------------------
# 3) gradient matching and 4) ELBO gap
# ----------------------------------------------------------------------
mu_n = np.array([-1.5, 0.5, 1.5])
r_n = resp(mu_n)
grad_true = (r_n * (x[:, None] - mu_n[None, :])).sum(axis=0) / sigma ** 2


def Q(mu, r):
    return np.sum(r * (np.log(pi)[None, :] + logpdf(x[:, None], mu[None, :])))


grad_q = np.zeros(K)
for k in range(K):
    e = np.zeros(K)
    e[k] = 1e-6
    grad_q[k] = (Q(mu_n + e, r_n) - Q(mu_n - e, r_n)) / 2e-6
print("\n== gradient matching ==")
print("||grad Q - grad L|| / ||grad L|| = %.3e"
      % (np.linalg.norm(grad_q - grad_true) / np.linalg.norm(grad_true)))
H_n = -np.sum(r_n * np.log(r_n))
print("conditional entropy H(r_n) = %.6f" % H_n)
print("max |Q(mu_n) + H - L(mu_n)| = %.3e"
      % abs(Q(mu_n, r_n) + H_n - loglik(mu_n)))


def elbo_gap(mu, mu_ref):
    r = resp(mu_ref)
    p = resp(mu)
    return np.sum(r * np.log(np.clip(r, 1e-300, None) /
                             np.clip(p, 1e-300, None)))


r1 = resp(mu_n)
mu_after = (r1 * x[:, None]).sum(axis=0) / r1.sum(axis=0)
print("gap at mu_n            = %.3e" % elbo_gap(mu_n, mu_n))
print("gap after one EM step  = %.6f" % elbo_gap(mu_after, mu_n))

# ----------------------------------------------------------------------
# 5) K-means: soft assignment -> hard assignment
# ----------------------------------------------------------------------
Kk, per = 3, 60
cen_true = np.array([[0.0, 2.0], [-1.8, -1.0], [1.8, -1.0]])
P = np.vstack([cen_true[k] + 0.8 * rng.normal(size=(per, 2))
               for k in range(Kk)])
init = cen_true + 0.6 * rng.normal(size=(Kk, 2))


def kmeans_hard(c, iters=30):
    for _ in range(iters):
        d = ((P[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        c = np.stack([P[lab == k].mean(axis=0) if np.any(lab == k) else c[k]
                      for k in range(Kk)])
    return c


c_hard = kmeans_hard(init.copy())
print("\n== soft k-means limit ==")
fracs, devs = [], []
for M in [0.1, 0.5, 1.0, 5.0, 20.0, 100.0]:
    c = init.copy()
    for _ in range(40):
        d = ((P[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        w = np.exp(-M * (d - d.min(axis=1, keepdims=True)))
        w /= w.sum(axis=1, keepdims=True)
        c = (w[:, :, None] * P[:, None, :]).sum(axis=0) / w.sum(axis=0)[:, None]
    d = ((P[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
    w = np.exp(-M * (d - d.min(axis=1, keepdims=True)))
    w /= w.sum(axis=1, keepdims=True)
    frac = np.mean(w.max(axis=1) > 0.999)
    dev = np.max(np.abs(c - c_hard))
    fracs.append(frac)
    devs.append(dev)
    print("M=%6.1f  hard frac=%.4f  max|c-c_hard|=%.6f" % (M, frac, dev))

# ----------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

ax = axes[0]
ax.plot(xs, f(xs), "b-", label=r"$f(x)=x^4$")
ax.plot(xs, g(xs), "r--", label="majorizer g(x)")
ax.plot([x0], [f(x0)], "ko", ms=4)
ax.annotate("", xy=(x_gd, f(x_gd)), xytext=(x0, f(x0)),
            arrowprops=dict(arrowstyle="->", color="green"))
ax.axvline(x_gd, color="green", ls=":", lw=1)
ax.text(x_gd + 0.05, 3.0, r"$x_1$", color="green")
ax.set_xlabel("x")
ax.set_ylabel("value")
ax.set_title("GD = minimise a quadratic majorizer")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(ll_em, "r-", lw=2, label="EM")
ax.plot(ll_gd, "b--", label="GD (eta)")
ax.set_xlabel("iteration")
ax.set_ylabel("log-likelihood")
ax.set_title("same optimum, EM needs fewer steps")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.semilogx([0.1, 0.5, 1.0, 5.0, 20.0, 100.0], fracs, "o-", label="hard fraction")
ax.set_xlabel("softness temperature M")
ax.set_ylabel(r"fraction with $\max_j C_{ij}>0.999$")
ax.set_title("K-means is the M -> infinity limit")
ax.set_ylim(-0.02, 1.05)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
outpath = os.path.join(HERE, "fig_05_06_gd_em.png")
plt.savefig(outpath, dpi=150)
print("\nsaved", outpath)
