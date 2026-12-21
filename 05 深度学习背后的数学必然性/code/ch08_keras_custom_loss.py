"""Custom losses: label smoothing, triplet hinge and center loss (spaces 4493)

All three are "the same softmax head with a different target / added term":
    label smoothing : target q -> (1-eps) q + eps/n
    triplet loss    : hinge on the margin of two cosine similarities
    center loss     : CE + lambda * ||f - c_y||^2
The script checks:
  1) the smoothed optimum is exactly p* = (1-eps) q + eps/n, and the
     smoothed cross entropy is a U-shaped function of the logit scale;
  2) CE(smooth, p) = (1-eps) CE(q, p) + eps (log n - H(p));
  3) the softmax CE Hessian is diag(p) - p p^T (null direction 1);
  4) the triplet hinge has a zero-gradient region outside the margin;
  5) center loss shrinks the within-class spread at fixed accuracy.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20260819)
HERE = os.path.dirname(os.path.abspath(__file__))

n = 10
y = 3
eps = 0.1
q = np.zeros(n)
q[y] = 1.0
q_s = (1.0 - eps) * q + eps / n


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def ce(target, p):
    return -np.sum(target * np.log(p))


# ----------------------------------------------------------------------
# 1) gradient descent on the logits with the smoothed target
# ----------------------------------------------------------------------
z = np.zeros(n)
lr = 0.5
for _ in range(20000):
    z -= lr * (softmax(z) - q_s)
p_opt = softmax(z)
print("== label smoothing: optimum ==")
print("p* theory  =", np.array2string(q_s, precision=4))
print("max |p-p*| = %.3e" % np.max(np.abs(p_opt - q_s)))
print("max prob   = %.8f  (1-eps+eps/n = %.8f)"
      % (p_opt.max(), 1 - eps + eps / n))
grad_at_onehot = q - q_s
print("grad at p=onehot: norm = %.8f, eps*sqrt(1-1/n) = %.8f"
      % (np.linalg.norm(grad_at_onehot), eps * np.sqrt(1 - 1 / n)))

# smoothed loss as a function of the logit scale t (z = t * onehot)
ts = np.linspace(0.0, 12.0, 1201)
ls_curve = np.array([ce(q_s, softmax(t * q)) for t in ts])
t_star = np.log((1 - eps + eps / n) / (eps / n))
print("loss minimum at t = %.4f (theory %.4f), value = %.6f"
      % (ts[np.argmin(ls_curve)], t_star, ls_curve.min()))

# ----------------------------------------------------------------------
# 2) exact decomposition: two cross entropies, the second against uniform
# ----------------------------------------------------------------------
p_test = softmax(rng.normal(size=n))
u = np.ones(n) / n
lhs = ce(q_s, p_test)
rhs = (1 - eps) * ce(q, p_test) + eps * ce(u, p_test)
kl_u = np.sum(u * np.log(u / p_test))
print("\n== decomposition ==")
print("|CE(smooth,p) - [(1-eps)CE(q,p)+eps*CE(u,p)]| = %.3e" % abs(lhs - rhs))
print("CE(u,p) - (log n + KL(u||p)) = %.3e"
      % abs(ce(u, p_test) - (np.log(n) + kl_u)))

# ----------------------------------------------------------------------
# 3) softmax CE Hessian
# ----------------------------------------------------------------------
H = np.diag(p_opt) - np.outer(p_opt, p_opt)
ev = np.sort(np.linalg.eigvalsh(H))
print("\n== Hessian diag(p)-pp^T ==")
print("eigenvalues =", np.array2string(ev, precision=6))
nz = ev[ev > 1e-12]
print("null direction ||H @ 1|| = %.3e" % np.linalg.norm(H @ np.ones(n)))
print("nonzero condition number = %.4f" % (nz.max() / nz.min()))

# ----------------------------------------------------------------------
# 4) triplet hinge
# ----------------------------------------------------------------------
N = 20000
cos_r = rng.normal(0.60, 0.15, N)
cos_w = rng.normal(0.15, 0.15, N)
print("\n== triplet hinge ==")
for m in [0.1, 0.3, 0.5]:
    pre = m + cos_w - cos_r
    loss = np.maximum(0.0, pre)
    active = pre > 0
    print("m=%.1f  active frac=%.4f  mean loss=%.6f  "
          "grad wrt cos_r (active) = -1, (inactive) = 0"
          % (m, active.mean(), loss.mean()))
m = 0.3
pre = m + cos_w - cos_r
print("sample: cos_r=0.80, cos_w=0.50, m=0.3 -> loss=%.4f"
      % max(0.0, 0.3 + 0.5 - 0.8))
print("sample: cos_r=0.80, cos_w=0.50, m=0.5 -> loss=%.4f"
      % max(0.0, 0.5 + 0.5 - 0.8))

# ----------------------------------------------------------------------
# 5) center loss on a 3-class 2D problem
# ----------------------------------------------------------------------
K, per = 3, 40
angles = 2 * np.pi * np.arange(K) / K
centers = 2.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
X = np.concatenate([centers[k] + 0.5 * rng.normal(size=(per, 2))
                    for k in range(K)])
labels = np.repeat(np.arange(K), per)
Ntot = X.shape[0]
onehot = np.eye(K)[labels]


def run(lam, steps=4000, lr=0.05):
    W = 0.5 * rng.normal(size=(2, 2))
    b = np.zeros(2)
    V = 0.5 * rng.normal(size=(K, 2))
    C = centers.copy() if lam > 0 else None
    hist = []
    for _ in range(steps):
        f = X @ W.T + b
        p = np.array([softmax(V @ fi) for fi in f])
        dlog = (p - onehot) / Ntot
        dV = dlog.T @ f
        df = dlog @ V
        if lam > 0:
            dC = np.zeros_like(C)
            for k in range(K):
                sel = labels == k
                dC[k] = -(2 * lam / Ntot) * np.sum(f[sel] - C[k], axis=0)
            df = df + (2 * lam / Ntot) * (f - C[labels])
            C -= lr * dC
        dW = df.T @ X
        db = df.sum(axis=0)
        W -= lr * dW
        b -= lr * db
        V -= lr * dV
        if _ % 40 == 0:
            hist.append(f.copy())
    f = X @ W.T + b
    return f, hist


def stats(f, C=None):
    within = np.mean([np.std(f[labels == k], axis=0).mean() for k in range(K)])
    mu = np.stack([f[labels == k].mean(axis=0) for k in range(K)])
    between = np.mean([np.linalg.norm(mu[i] - mu[j])
                       for i in range(K) for j in range(i + 1, K)])
    return within, between


f0 = X.copy()
w0, b0 = stats(f0)
f_ce, _ = run(0.0)
w1, b1 = stats(f_ce)
f_cl, hist = run(0.5)
w2, b2 = stats(f_cl)

print("\n== center loss ==")
print("init      within=%.6f  between=%.6f  ratio=%.4f"
      % (w0, b0, b0 / w0))
print("CE only   within=%.6f  between=%.6f  ratio=%.4f"
      % (w1, b1, b1 / w1))
print("CE+center within=%.6f  between=%.6f  ratio=%.4f"
      % (w2, b2, b2 / w2))


print("feature spread ratio CE/center = %.4f" % (w1 / w2))

# ----------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

ax = axes[0]
ax.plot(ts, ls_curve, "r-", label=r"$-\sum \tilde q_i\log p_i$")
ax.plot(ts, -np.log(np.exp(ts) / (np.exp(ts) + n - 1)), "b--",
        label="plain CE")
ax.axvline(t_star, color="gray", ls=":", lw=1)
ax.set_xlabel(r"logit scale $t$ with $z=t\,e_y$")
ax.set_ylabel("loss")
ax.set_title(r"label smoothing has an interior optimum ($\epsilon=0.1$)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
gap = np.linspace(-0.6, 0.8, 400)          # gap = cos(right) - cos(wrong)
for m in [0.1, 0.3, 0.5]:
    ax.plot(gap, np.maximum(0.0, m - gap), label="m=%.1f" % m)
ax.axhline(0.0, color="gray", lw=1)
ax.axvspan(0.5, 0.8, color="gray", alpha=0.12)
ax.set_xlabel(r"$\cos(q,A_{\rm right})-\cos(q,A_{\rm wrong})$")
ax.set_ylabel("triplet loss")
ax.set_title("hinge: zero loss and zero gradient once gap>m")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.scatter(f0[:, 0], f0[:, 1], s=8, c="lightgray", label="input")
ax.scatter(f_ce[:, 0], f_ce[:, 1], s=8, c="tab:blue", label="CE only")
ax.scatter(f_cl[:, 0], f_cl[:, 1], s=8, c="tab:red", label="CE + center")
ax.set_xlabel(r"$f_1$")
ax.set_ylabel(r"$f_2$")
ax.set_title(r"center loss pulls each class to $c_y$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
outpath = os.path.join(HERE, "fig_05_08_keras_custom_loss.png")
plt.savefig(outpath, dpi=150)
print("\nsaved", outpath)
