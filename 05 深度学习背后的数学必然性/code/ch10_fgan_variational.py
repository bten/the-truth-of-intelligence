"""f-GAN: the variational lower bound of an f-divergence (spaces 6016)

D_f(P||Q) = max_T E_p[T] - E_q[g(T)],  g = convex conjugate of f.
The script checks the bound for KL, reverse KL, TV, chi^2, Hellinger and JS,
and shows that the range constraint on T is what makes TV finite.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(1)
n = 5
p = np.random.dirichlet(np.ones(n) * 2.0)
q = np.random.dirichlet(np.ones(n) * 2.0)
u = p / q


def f_kl(x):
    return x * np.log(x)


def g_kl(t):
    return np.exp(t - 1)


def f_rkl(x):
    return -np.log(x)


def g_rkl(t):
    return -1.0 - np.log(-t)


def f_tv(x):
    return 0.5 * np.abs(x - 1.0)


def g_tv(t):
    return t


def f_chi(x):
    return (1.0 - x) ** 2 / x


def g_chi(t):
    return 2.0 - 2.0 * np.sqrt(1.0 - t)


def f_hel(x):
    return (np.sqrt(x) - 1.0) ** 2


def g_hel(t):
    return t / (1.0 - t)


def f_js(x):
    return 0.5 * x * np.log(2 * x / (1 + x)) + 0.5 * np.log(2 / (1 + x))


def g_js(t):
    return -0.5 * np.log(2.0 - np.exp(2.0 * t))


def exact(name):
    if name == "KL":
        return np.sum(p * np.log(p / q))
    if name == "revKL":
        return np.sum(q * np.log(q / p))
    if name == "TV":
        return 0.5 * np.sum(np.abs(p - q))
    if name == "chi2":
        return np.sum((p - q) ** 2 / p)
    if name == "Hellinger":
        return np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)
    if name == "JS":
        m = 0.5 * (p + q)
        return 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))


def t_star(name):
    if name == "KL":
        return 1.0 + np.log(u)
    if name == "revKL":
        return -1.0 / u
    if name == "TV":
        return 0.5 * np.sign(u - 1.0)
    if name == "chi2":
        return 1.0 - 1.0 / u ** 2
    if name == "Hellinger":
        return 1.0 - 1.0 / np.sqrt(u)
    if name == "JS":
        return 0.5 * np.log(2.0 * u / (1.0 + u))


specs = {
    "KL": g_kl,
    "revKL": g_rkl,
    "TV": g_tv,
    "chi2": g_chi,
    "Hellinger": g_hel,
    "JS": g_js,
}

exact_vals, bound_vals = [], []
for name, g in specs.items():
    ts = t_star(name)
    bound = np.sum(p * ts - q * g(ts))       # value at the analytic optimum
    exact_vals.append(exact(name))
    bound_vals.append(bound)

print("== f-divergence: exact vs variational bound ==")
for name, e, b in zip(specs, exact_vals, bound_vals):
    print(f"{name:10s}: exact={e:.10f}, bound={b:.10f}, |err|={abs(e-b):.2e}")

# JS through the sigmoid / binary cross-entropy form
T_js = np.log(p / q)
bce = np.sum(p * np.log(1 / (1 + np.exp(-T_js))) +
             q * np.log(1 - 1 / (1 + np.exp(-T_js)))) + np.log(4)
js = exact("JS")
print(f"\nJS sigmoid form: 2*JS={2*js:.10f}, BCE+log4={bce:.10f}, "
      f"|err|={abs(2*js-bce):.2e}")

# TV without a range constraint grows linearly with the allowed T range
cs = np.array([0.5, 1, 2, 5, 10, 20])
tv_bounds = []
for c in cs:
    T = np.linspace(-c, c, 40001)
    vals = p[:, None] * T[None, :] - q[:, None] * T[None, :]
    tv_bounds.append(np.sum(np.max(vals, axis=1)))
tv_bounds = np.array(tv_bounds)
print("\nTV bound vs allowed T range c:")
for c, b in zip(cs, tv_bounds):
    print(f"c={c:4.1f}: bound={b:.6f}, 2*c*TV={2*c*exact('TV'):.6f}")

# entropy bound of JS
print(f"\nJS <= 0.5*log2: JS={js:.6f}, bound={0.5*np.log(2):.6f}")

# --- plot ---
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
names = list(specs.keys())
xpos = np.arange(len(names))
ax = axes[0]
ax.bar(xpos - 0.18, exact_vals, width=0.36, label="exact $D_f$")
ax.bar(xpos + 0.18, bound_vals, width=0.36, label="variational bound")
ax.set_xticks(xpos)
ax.set_xticklabels(names, rotation=20, fontsize=8)
ax.set_ylabel("nats")
ax.set_title("exact vs $\\max_T$ bound")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ax.plot(cs, tv_bounds, "o-", lw=2, label="TV bound")
ax.plot(cs, 2 * cs * exact("TV"), "--", lw=2, label=r"$2c\cdot$TV")
ax.set_xlabel("allowed range $|T|\\leq c$")
ax.set_ylabel("bound")
ax.set_title("TV needs the range constraint")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
uu = np.logspace(-2, 2, 400)
for name in ["KL", "JS", "chi2", "Hellinger"]:
    if name == "KL":
        tt = 1 + np.log(uu)
    elif name == "JS":
        tt = 0.5 * np.log(2 * uu / (1 + uu))
    elif name == "chi2":
        tt = 1 - 1 / uu ** 2
    else:
        tt = 1 - 1 / np.sqrt(uu)
    ax.plot(uu, tt, lw=2, label=name + r" $T^*(u)$")
ax.set_xscale("log")
ax.set_xlabel(r"$u=p/q$")
ax.set_ylabel(r"$T^*(u)$")
ax.set_title("optimal critic is a density-ratio function")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_fgan_variational.png", dpi=150)
print("\nsaved fig_05_10_fgan_variational.png")
