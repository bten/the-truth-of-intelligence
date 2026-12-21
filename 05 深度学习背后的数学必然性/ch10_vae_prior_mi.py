"""VAE = minimizing the prior mismatch + maximizing mutual information (spaces 6088)

Two checks:
  1) With an optimal decoder, the VAE KL objective splits exactly into
        E_x KL(p(z|x)||q(z)) - I(X;Z) = KL(p(z)||q(z));
  2) With a finite-capacity Gaussian decoder, the optimum keeps I(X;Z)>0,
     so the prior term does not collapse the encoder.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(0)
K, M = 3, 6                      # |X|, |Z|
logits = np.random.randn(K, M) * 1.2
px = np.ones(K) / K
q = np.ones(M) / M               # prior q(z): uniform


def softmax_rows(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def encoder(alpha):
    """Temperature alpha: alpha=0 makes p(z|x) independent of x."""
    return softmax_rows(alpha * logits)


def quantities(alpha):
    P = encoder(alpha)                       # p(z|x)
    pz = px @ P                              # p(z) = E_x p(z|x)
    I = np.sum(px[:, None] * P * np.log(P / pz[None, :]))
    EKL = np.sum(px[:, None] * P * np.log(P / q[None, :]))
    KL_pz_q = np.sum(pz * np.log(pz / q))

    # Optimal decoder q(x|z) = p(x|z) = p(x)p(z|x)/p(z)
    Qxz = (px[:, None] * P) / pz[None, :]
    direct_opt = np.sum(px[:, None] * P *
                        np.log((px[:, None] * P) / (q[None, :] * Qxz)))
    return dict(P=P, pz=pz, I=I, EKL=EKL, KL_pz_q=KL_pz_q,
                direct_opt=direct_opt)


base = quantities(1.0)
print("== Identity (alpha=1, optimal decoder) ==")
print(f"I(X;Z)                        = {base['I']:.12f}")
print(f"E_x KL(p(z|x)||q(z))           = {base['EKL']:.12f}")
print(f"KL(p(z)||q(z))                 = {base['KL_pz_q']:.12f}")
print(f"direct KL(p(x)p(z|x)||q(z)q(x|z)) = {base['direct_opt']:.12e}")
print(f"split residual |EKL-I-KL(p(z)||q)| = "
      f"{abs(base['EKL'] - base['I'] - base['KL_pz_q']):.3e}")
print(f"deviation from direct KL       = "
      f"{abs(base['direct_opt'] - base['KL_pz_q']):.3e}")

alphas = np.linspace(0.0, 3.0, 61)
I_a = np.array([quantities(a)["I"] for a in alphas])
EKL_a = np.array([quantities(a)["EKL"] for a in alphas])
KL_a = np.array([quantities(a)["KL_pz_q"] for a in alphas])
loss_opt = np.array([quantities(a)["direct_opt"] for a in alphas])

print("\n== Temperature scan (optimal decoder) ==")
for a in [0.0, 0.5, 1.0, 2.0, 3.0]:
    r = quantities(a)
    print(f"alpha={a:.1f}: I={r['I']:.6f}, EKL={r['EKL']:.6f}, "
          f"loss=KL(p(z)||q)={r['direct_opt']:.6f}")
imin = int(np.argmin(loss_opt))
print(f"loss minimum at alpha={alphas[imin]:.3f}, I={I_a[imin]:.6f}")

# --- Finite-capacity Gaussian decoder: X is +-m, Z = alpha X + N(0,1) ---
m = 2.0
x2 = m ** 2
a_grid = np.linspace(0.0, 1.2, 121)


def normal_logpdf(z, mean, var):
    return -0.5 * np.log(2 * np.pi * var) - (z - mean) ** 2 / (2 * var)


# Gauss-Hermite quadrature for E over standard normal
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(80)
gh_w = gh_w / np.sqrt(2 * np.pi)


def gauss_vae(alpha, s2=1.0):
    # p(z) = 0.5 N(alpha*m,1) + 0.5 N(-alpha*m,1)
    var_z = alpha ** 2 * x2 + 1.0
    # entropy of the mixture by quadrature around each component
    def mix_logpdf(z):
        return np.log(0.5 * np.exp(normal_logpdf(z, alpha * m, 1.0)) +
                      0.5 * np.exp(normal_logpdf(z, -alpha * m, 1.0)))
    # integrate over z: use quadrature centered at both components
    ent = 0.0
    for c in [alpha * m, -alpha * m]:
        z = c + np.sqrt(1.0) * gh_x
        ent -= 0.5 * np.sum(gh_w * mix_logpdf(z))
    hz = ent
    hz_given_x = 0.5 * np.log(2 * np.pi * np.e * 1.0)
    I = hz - hz_given_x
    # E[-log q(x|z)] with q(x|z)=N(z,s2), x=+-m
    recon = 0.5 * np.log(2 * np.pi * s2) + ((1 - alpha) ** 2 * x2 + 1.0) / (2 * s2)
    # E_x KL(N(alpha x,1)||N(0,1)) = 0.5 alpha^2 E[x^2]
    ekl = 0.5 * alpha ** 2 * x2
    return recon + ekl, I, var_z


g_loss = np.array([gauss_vae(a)[0] for a in a_grid])
g_I = np.array([gauss_vae(a)[1] for a in a_grid])
j = int(np.argmin(g_loss))
print("\n== Gaussian decoder with finite capacity ==")
print(f"alpha=0.0: loss={gauss_vae(0)[0]:.6f}, I={gauss_vae(0)[1]:.6f}")
print(f"alpha=0.5: loss={gauss_vae(0.5)[0]:.6f}, I={gauss_vae(0.5)[1]:.6f}")
print(f"alpha=1.0: loss={gauss_vae(1.0)[0]:.6f}, I={gauss_vae(1.0)[1]:.6f}")
print(f"optimum alpha={a_grid[j]:.3f}, loss={g_loss[j]:.6f}, I={g_I[j]:.6f}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax = axes[0]
ax.plot(alphas, I_a, label=r"$I(X;Z)$", lw=2)
ax.plot(alphas, EKL_a, label=r"$E_x\,\mathrm{KL}(p(z|x)\|q(z))$", lw=2)
ax.plot(alphas, KL_a, label=r"$\mathrm{KL}(p(z)\|q(z))$", lw=2, ls="--")
ax.set_xlabel(r"temperature $\alpha$")
ax.set_ylabel("nats")
ax.set_title("MI, prior term, and aggregate mismatch")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(a_grid, g_loss, lw=2, label="VAE loss (Gaussian decoder)")
ax.plot(a_grid, g_I, lw=2, ls="--", label=r"$I(X;Z)$")
ax.axvline(a_grid[j], color="gray", ls=":", lw=1)
ax.set_xlabel(r"encoder gain $\alpha$")
ax.set_ylabel("nats")
ax.set_title("Finite decoder keeps $I>0$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_vae_prior_mi.png", dpi=150)
print("\nsaved fig_05_10_vae_prior_mi.png")
