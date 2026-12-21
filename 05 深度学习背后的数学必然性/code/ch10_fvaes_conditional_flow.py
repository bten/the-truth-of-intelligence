"""f-VAEs: conditional flows behind the VAE posterior (spaces 5977)

The VAE objective is a KL between joint distributions.  Replacing the
Gaussian posterior p(z|x) by a conditional flow p(z|x) = pushforward of
q(u) through F_x changes variables, so the log-determinant of F_x enters
the loss.  The script checks:

  1) the change-of-variable identity against a direct grid KL;
  2) the affine flow recovers the standard Gaussian VAE loss exactly;
  3) the flow-only special case has a constant reconstruction term.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(2)
s = 0.5                      # decoder std: q(x|z) = N(x; z, s^2)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(120)
GH_W = GH_W / np.sqrt(2 * np.pi)


def logN(z, mean, var):
    return -0.5 * np.log(2 * np.pi * var) - (z - mean) ** 2 / (2 * var)


def flow(u, x, a):
    mu = 0.8 * np.sin(2 * x)
    sig = 0.35 + 0.4 / (1 + np.exp(-x))
    F = sig * u + mu + a * np.tanh(u)
    dF = sig + a * (1 - np.tanh(u) ** 2)
    return F, dF


def flow_loss(x, a):
    """E_{u~N(0,1)} log[q(u) / (|F'| q(F) q(x|F))] by Gauss-Hermite."""
    F, dF = flow(GH_X, x, a)
    integrand = (logN(GH_X, 0, 1) - np.log(np.abs(dF))
                 - logN(F, 0, 1) - logN(x, F, s ** 2))
    return np.sum(GH_W * integrand)


_best_cache = {}


def best_flow(x):
    if x in _best_cache:
        return _best_cache[x]
    aa = np.linspace(-0.9, 0.9, 361)
    ls = np.array([flow_loss(x, a) for a in aa])
    j = int(np.argmin(ls))
    _best_cache[x] = (aa[j], ls[j])
    return _best_cache[x]


def grid_kl(x, a, zmin=-4.5, zmax=4.5, nz=4001):
    """Direct KL(p(z|x)||q(z)q(x|z)) on a z-grid, p from inverse flow."""
    z = np.linspace(zmin, zmax, nz)
    u = np.empty_like(z)
    lo = np.full_like(z, -12.0)
    hi = np.full_like(z, 12.0)
    for _ in range(60):                 # bisection for F(u)=z
        mid = 0.5 * (lo + hi)
        Fm, _ = flow(mid, x, a)
        too_low = Fm < z
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    u = 0.5 * (lo + hi)
    _, dF = flow(u, x, a)
    pz = np.exp(logN(u, 0, 1)) / np.abs(dF)
    integrand = pz * (logN(u, 0, 1) - np.log(np.abs(dF))
                      - logN(z, 0, 1) - logN(x, z, s ** 2))
    return np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(z))


xs = [-1.5, -0.5, 0.5, 1.5]
print("== change of variables: quadrature vs direct grid KL ==")
for x in xs:
    lq = flow_loss(x, 0.6)
    lg = grid_kl(x, 0.6)
    print(f"x={x:+.1f}: quadrature={lq:.8f}, grid={lg:.8f}, "
          f"|diff|={abs(lq-lg):.2e}")

print("\n== affine flow = standard VAE ==")
max_res = 0.0
for x in xs:
    mu = 0.8 * np.sin(2 * x)
    sig = 0.35 + 0.4 / (1 + np.exp(-x))
    kl = 0.5 * (mu ** 2 + sig ** 2 - 1 - np.log(sig ** 2))
    recon = 0.5 * np.log(2 * np.pi * s ** 2) \
        + (sig ** 2 + (mu - x) ** 2) / (2 * s ** 2)
    gen = flow_loss(x, 0.0)
    res = abs(gen - (kl + recon))
    max_res = max(max_res, res)
    print(f"x={x:+.1f}: general={gen:.8f}, KL+recon={kl+recon:.8f}, "
          f"residual={res:.2e}")
print(f"max residual over x: {max_res:.2e}")

print("\n== nonlinear flow: a=0 is the Gaussian special case ==")
for x in xs:
    l0 = flow_loss(x, 0.0)
    ab, lb = best_flow(x)
    print(f"x={x:+.1f}: a=0 loss={l0:.6f}, best a={ab:+.3f}, "
          f"loss={lb:.6f}, gain={l0-lb:.6f}")

print("\n== log-determinant variation ==")
for a in [0.0, 0.6]:
    uu = np.linspace(-4, 4, 2001)
    _, dF = flow(uu, 0.5, a)
    print(f"a={a:.1f}: log|F'| range [{np.log(dF).min():.6f}, "
          f"{np.log(dF).max():.6f}], width={np.log(dF).max()-np.log(dF).min():.6f}")

print("\n== flow-only special case ==")
recon_const = np.sum(GH_W * (0.5 * np.log(2 * np.pi * 1.0) + 0.5 * GH_X ** 2))
print(f"constant reconstruction = {0.5*np.log(2*np.pi)+0.5:.10f}, "
      f"quadrature = {recon_const:.10f}")

# --- plot ---
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
zz = np.linspace(-4, 4, 800)
ax = axes[0]
x0 = 0.5
ab0, _ = best_flow(x0)
F, dF = flow(zz, x0, ab0)
uu = np.empty_like(zz)
lo = np.full_like(zz, -12.0)
hi = np.full_like(zz, 12.0)
for _ in range(60):
    mid = 0.5 * (lo + hi)
    Fm, _ = flow(mid, x0, ab0)
    lo = np.where(Fm < zz, mid, lo)
    hi = np.where(Fm < zz, hi, mid)
uu = 0.5 * (lo + hi)
_, dFu = flow(uu, x0, ab0)
p_flow = np.exp(logN(uu, 0, 1)) / np.abs(dFu)
mu0 = 0.8 * np.sin(2 * x0)
sig0 = 0.35 + 0.4 / (1 + np.exp(-x0))
p_gauss = np.exp(logN(zz, mu0, sig0 ** 2))
ax.plot(zz, p_flow, lw=2, label=rf"flow ($a={ab0:+.2f}$)")
ax.plot(zz, p_gauss, "--", lw=2, label="Gaussian ($a=0$)")
ax.set_xlabel("z")
ax.set_ylabel(r"$p(z|x)$")
ax.set_title("conditional flow is skewed")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
uu2 = np.linspace(-3, 3, 500)
for a in [0.0, 0.6]:
    _, dF2 = flow(uu2, 0.5, a)
    ax.plot(uu2, np.log(dF2), lw=2, label=f"a={a}")
ax.set_xlabel("u")
ax.set_ylabel(r"$\log|F_x'(u)|$")
ax.set_title("log-determinant term")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
l0 = [flow_loss(x, 0.0) for x in xs]
lb = [best_flow(x)[1] for x in xs]
xpos = np.arange(len(xs))
ax.bar(xpos - 0.2, l0, width=0.4, label="Gaussian ($a=0$)")
ax.bar(xpos + 0.2, lb, width=0.4, label="best conditional flow")
ax.set_xticks(xpos)
ax.set_xticklabels([f"x={x:+.1f}" for x in xs], fontsize=8)
ax.set_ylabel("loss")
ax.set_title("flow family contains the Gaussian")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_05_10_fvaes_flow.png", dpi=150)
print("\nsaved fig_05_10_fvaes_flow.png")
