"""One-step VAE clustering: a mixture prior turns the posterior into a GMM
(spaces 5887)

The latent variable is (z, y) with y discrete.  Choosing
q(z, y) = q(z|y) q(y) makes the prior a Gaussian mixture, and the
responsibility p(y|z) is obtained by minimizing a soft-assignment loss.
The script checks:

  1) a GMM prior fits the aggregate posterior much better than N(0, I);
  2) responsibilities recover the generating cluster;
  3) KL(p(y|z)||uniform) = log K - H(p(y|z)) is an entropy bonus, and the
     combined objective has the Bayes posterior as its unique minimizer.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(3)
K, d, n_per = 3, 2, 200
sig_data = 0.5
sig_enc = 0.7
angles = 2 * np.pi * np.arange(K) / K
centers = 3.0 * np.column_stack([np.cos(angles), np.sin(angles)])

X, labels = [], []
for k in range(K):
    X.append(centers[k] + sig_data * np.random.randn(n_per, d))
    labels.append(np.full(n_per, k))
X = np.vstack(X)
labels = np.concatenate(labels)
N = len(X)


def logN(z, mean, var):
    z = np.atleast_2d(z)
    return -0.5 * np.sum(np.log(2 * np.pi * var)
                         + (z - mean) ** 2 / var, axis=1)


def logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


# --- KL to a single N(0, I) ---
kl_single = 0.5 * np.sum(X ** 2 + sig_enc ** 2 - 1
                         - np.log(sig_enc ** 2), axis=1)

# --- KL to the GMM prior q(z) = (1/K) sum_y N(mu_y, I) ---
M = 4000
kl_gmm = np.empty(N)
for i, x in enumerate(X):
    zs = x + sig_enc * np.random.randn(M, d)
    logq = logsumexp(np.stack([logN(zs, centers[k], 1.0)
                               for k in range(K)], axis=1), axis=1) - np.log(K)
    logqx = logN(zs, x, sig_enc ** 2)
    kl_gmm[i] = np.mean(logqx - logq)

# --- responsibilities at z = encoder mean ---
logits = np.stack([logN(X, centers[k], 1.0) for k in range(K)], axis=1)
logits -= np.log(K)
resp = np.exp(logits - logsumexp(logits, axis=1)[:, None])
pred = np.argmax(resp, axis=1)
acc = np.mean(pred == labels)

print("== aggregate posterior fit ==")
print(f"single Gaussian N(0,I): mean KL = {kl_single.mean():.6f}, "
      f"median = {np.median(kl_single):.6f}")
print(f"GMM prior             : mean KL = {kl_gmm.mean():.6f}, "
      f"median = {np.median(kl_gmm):.6f}")
print(f"reduction = {kl_single.mean() - kl_gmm.mean():.6f} nats")
print(f"responsibility accuracy = {acc:.6f}")

# --- entropy / uniform identity ---
rs = np.array([[0.5, 0.5], [0.8, 0.2], [1.0, 0.0]])
print("\n== KL(r||uniform) = log K - H(r) ==")
for r in rs:
    H = -np.sum(r * np.log(r + 1e-300))
    kl = np.sum(r * np.log(r + 1e-300) + r * np.log(2))
    print(f"r={r}: H={H:.6f}, log2-H={np.log(2)-H:.6f}, KL={kl:.6f}")

# --- Bayes responsibility as the minimizer of the soft-assignment loss ---
q1, q2 = 0.8, 0.2
rr = np.linspace(1e-6, 1 - 1e-6, 200001)
loss = -(rr * np.log(q1) + (1 - rr) * np.log(q2)) \
    + rr * np.log(rr / 0.5) + (1 - rr) * np.log((1 - rr) / 0.5)
r_num = rr[np.argmin(loss)]
r_bayes = q1 / (q1 + q2)
print("\n== responsibility objective ==")
print(f"numeric minimizer r = {r_num:.6f}")
print(f"Bayes r = q1/(q1+q2) = {r_bayes:.6f}, "
      f"error = {abs(r_num-r_bayes):.2e}")

# --- plot ---
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
ax = axes[0]
for k in range(K):
    ax.scatter(X[labels == k, 0], X[labels == k, 1], s=5, alpha=0.35)
    ax.scatter(*centers[k], marker="x", s=80, c="k")
theta = np.linspace(0, 2 * np.pi, 200)
for rad, ls in [(1, ":"), (2, "--")]:
    ax.plot(rad * np.cos(theta), rad * np.sin(theta), "k", ls=ls, lw=0.8)
ax.set_aspect("equal")
ax.set_title("data, cluster centers, $N(0,I)$")
ax.set_xlabel("z1")
ax.set_ylabel("z2")
ax.grid(alpha=0.3)

ax = axes[1]
bins = np.linspace(0, max(kl_single.max(), kl_gmm.max()), 40)
ax.hist(kl_single, bins=bins, alpha=0.55, label="single Gaussian")
ax.hist(kl_gmm, bins=bins, alpha=0.55, label="GMM prior")
ax.set_xlabel("per-sample KL")
ax.set_ylabel("count")
ax.set_title("GMM prior fits much better")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(rr, loss, lw=2)
ax.axvline(r_bayes, color="k", ls="--", lw=1)
ax.set_xlabel(r"responsibility $r=p(y=1|z)$")
ax.set_ylabel("soft-assignment loss")
ax.set_title("Bayes posterior is the minimizer")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_vae_clustering.png", dpi=150)
print("\nsaved fig_05_10_vae_clustering.png")
