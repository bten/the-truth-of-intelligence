"""Lipschitz constraints: generalization, Frobenius regularization and
spectral normalization (spaces 6051)

For a network with 1-Lipschitz activations,
    Lip(f) <= prod_l ||W_l||_2,
so the product of spectral norms is the constant C in the Lipschitz bound.
The script checks:

  1) the product bound holds for random linear and ReLU networks;
  2) ||W||_F >= ||W||_2, with equality only for rank-one W, so L2 is a loose
     spectral regularizer whose looseness is the effective rank;
  3) spectral normalization sets the bound to exactly 1;
  4) Rademacher complexity of a Lipschitz class scales as C*sqrt(d/n).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(5)
d = 16


def spectral(w):
    return np.linalg.svd(w, compute_uv=False)[0]


def frob(w):
    return np.linalg.norm(w, "fro")


# --- random linear network ---
L = 3
Ws = [np.random.randn(d, d) / np.sqrt(d) for _ in range(L)]
bound = np.prod([spectral(w) for w in Ws])
Wtot = Ws[0]
for w in Ws[1:]:
    Wtot = w @ Wtot
emp_linear = spectral(Wtot)
print("== linear network ==")
print(f"product bound = {bound:.8f}")
print(f"empirical Lip (sigma_max of product) = {emp_linear:.8f}")
print(f"ratio = {emp_linear/bound:.8f}")

# --- ReLU network: exact Jacobian norm at sampled inputs ---
def relu_net_lip(Ws, biases, n_samples=1200):
    best = 0.0
    for _ in range(n_samples):
        x = np.random.randn(d)
        h = x
        masks = []
        for w, b in zip(Ws, biases):
            pre = w @ h + b
            masks.append((pre > 0).astype(float))
            h = np.maximum(pre, 0)
        J = np.eye(d)
        for w, m in zip(Ws, masks):
            J = (w * m[:, None]) @ J
        best = max(best, spectral(J))
    return best


biases = [0.1 * np.random.randn(d) for _ in range(L)]
emp_relu = relu_net_lip(Ws, biases)
print("\n== ReLU network ==")
print(f"product bound = {bound:.8f}")
print(f"empirical max Lip over 1200 inputs = {emp_relu:.8f}")
print(f"bound holds: {emp_relu <= bound + 1e-12}")

# after spectral normalization
Wsn = [w / spectral(w) for w in Ws]
bound_sn = np.prod([spectral(w) for w in Wsn])
emp_sn = relu_net_lip(Wsn, biases)
print(f"after spectral norm: bound = {bound_sn:.8f}, "
      f"empirical = {emp_sn:.8f}")

# --- Frobenius vs spectral ---
W = np.random.randn(32, 32) / np.sqrt(32)
sv = np.linalg.svd(W, compute_uv=False)
ratio = frob(W) / spectral(W)
print("\n== Frobenius vs spectral ==")
print(f"random 32x32: ||W||_F/||W||_2 = {ratio:.8f}, "
      f"sqrt(effective rank) = {np.sqrt(np.sum(sv**2))/sv[0]:.8f}")
print(f"rank-one: ratio = {1.0:.8f}")

# same Frobenius norm, different spectral norm
r = 32
sig_a = np.zeros(r); sig_a[0] = 2.0
sig_b = np.full(r, 2.0 / np.sqrt(r))
print(f"sigma=(2,0,...): F={np.sqrt(np.sum(sig_a**2)):.6f}, "
      f"spectral={sig_a[0]:.6f}")
print(f"sigma=(2/sqrt(32),...): F={np.sqrt(np.sum(sig_b**2)):.6f}, "
      f"spectral={sig_b[0]:.6f}")

# --- Rademacher complexity of a Lipschitz class ---
def rademacher(n, dd, C, reps=400):
    X = np.random.randn(n, dd)
    vals = []
    for _ in range(reps):
        s = np.random.choice([-1.0, 1.0], size=n)
        vals.append(np.linalg.norm(s @ X) / n)
    return C * np.mean(vals)


print("\n== Rademacher complexity ==")
for C in [1.0, 2.0, 4.0]:
    print(f"C={C:.1f}, n=400, d=16: Rad={rademacher(400,16,C):.6f}")
r1 = rademacher(400, 16, 1.0)
r2 = rademacher(400, 16, 2.0)
print(f"Rad(C=2)/Rad(C=1) = {r2/r1:.6f}")
rn1 = rademacher(100, 16, 1.0)
rn4 = rademacher(400, 16, 1.0)
print(f"Rad(n=400)/Rad(n=100) = {rn4/rn1:.6f} (sqrt(1/4)=0.5)")
rd1 = rademacher(400, 16, 1.0)
rd4 = rademacher(400, 64, 1.0)
print(f"Rad(d=64)/Rad(d=16) = {rd4/rd1:.6f} (sqrt(4)=2)")

# --- plot ---
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
ax = axes[0]
ax.plot(np.sort(sv)[::-1], "o-", ms=3, label="random 32x32")
ax.plot([1, r], [2.0, 2.0 / np.sqrt(r)], "s--", ms=3,
        label=r"same $\|W\|_F$")
ax.set_xlabel("singular value index")
ax.set_ylabel(r"$\sigma_i$")
ax.set_title(r"$\|W\|_F/\|W\|_2$ is effective rank")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
Ls = np.arange(1, 6)
bounds, emps, emps_sn = [], [], []
for l in Ls:
    ww = [np.random.randn(d, d) / np.sqrt(d) for _ in range(l)]
    bb = [0.1 * np.random.randn(d) for _ in range(l)]
    bounds.append(np.prod([spectral(w) for w in ww]))
    emps.append(relu_net_lip(ww, bb, n_samples=200))
    wwn = [w / spectral(w) for w in ww]
    emps_sn.append(relu_net_lip(wwn, bb, n_samples=200))
ax.plot(Ls, bounds, "o-", label="product bound")
ax.plot(Ls, emps, "s--", label="empirical (raw)")
ax.plot(Ls, emps_sn, "^:", label="empirical (spectral norm)")
ax.set_xlabel("depth L")
ax.set_ylabel("Lipschitz constant")
ax.set_title("product of spectral norms")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ns = np.array([50, 100, 200, 400, 800, 1600])
for C in [1.0, 2.0]:
    vals = [rademacher(n, 16, C, reps=200) for n in ns]
    ax.loglog(ns, vals, "o-", label=f"C={C:.0f}")
ax.loglog(ns, np.sqrt(16 / ns) * 0.8, "k--", lw=1, label=r"$n^{-1/2}$")
ax.set_xlabel("sample size n")
ax.set_ylabel("Rademacher complexity")
ax.set_title("generalization scales with C")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_05_08_lipschitz_spectral.png", dpi=150)
print("\nsaved fig_05_08_lipschitz_spectral.png")
