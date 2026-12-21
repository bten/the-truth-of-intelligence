"""Dropout: zeroing, rescaling and the ensemble view (spaces 4521)

Inverted dropout divides the kept units by (1-p):
    y_i = m_i x_i / (1-p),   m_i ~ Bernoulli(1-p),
so that
    E[y_i] = x_i,   Var(y_i) = x_i^2 * p/(1-p).
The script checks:
  1) the mean/variance identity by Monte Carlo;
  2) the exact average over all 2^d masks equals the full linear layer, and
     the induced expected loss is (y-wx)^2 + p/(1-p) * sum_i (w_i x_i)^2;
  3) the relative noise std sqrt(p/(1-p));
  4) the Jensen gap of the "test-time ensemble" claim for a nonlinear net;
  5) the 1/sqrt(K) variance reduction of averaging K masks.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20260818)
HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1) mean / variance of inverted dropout
# ----------------------------------------------------------------------
p = 0.3
x = np.array([1.5, -0.7, 2.0, 0.4])
N = 400000
mask = rng.random((N, x.size)) >= p
y = x * mask / (1.0 - p)
mean_mc = y.mean(axis=0)
var_mc = y.var(axis=0)
mean_th = x
var_th = x ** 2 * p / (1.0 - p)
print("== mean / variance ==")
print("mean MC      =", np.array2string(mean_mc, precision=6))
print("mean theory  =", np.array2string(mean_th, precision=6))
print("max |mean err| = %.3e" % np.max(np.abs(mean_mc - mean_th)))
print("var  theory  =", np.array2string(var_th, precision=6))
print("max |var rel err| = %.3e"
      % np.max(np.abs(var_mc - var_th) / var_th))

# ----------------------------------------------------------------------
# 2) exact enumeration of all 2^d masks for a linear layer
# ----------------------------------------------------------------------
d = 12
w = rng.normal(size=d) / np.sqrt(d)
xin = rng.normal(size=d)
target = 1.0
c = w * xin / (1.0 - p)

bits = ((np.arange(2 ** d)[:, None] >> np.arange(d)) & 1).astype(float)
kept = bits.sum(axis=1)
prob = p ** (d - kept) * (1.0 - p) ** kept
pred = bits @ c
mean_pred = np.sum(prob * pred)
loss_enum = np.sum(prob * (target - pred) ** 2)

mc_mask = (rng.random((200000, d)) >= p).astype(float)
mc_pred = mc_mask @ c
loss_mc = np.mean((target - mc_pred) ** 2)

full = w @ xin
penalty = p / (1.0 - p) * np.sum((w * xin) ** 2)
loss_analytic = (target - full) ** 2 + penalty
print("\n== exact mask enumeration (d=12) ==")
print("E[pred] - w.x        = %.3e" % (mean_pred - full))
print("loss enum            = %.8f" % loss_enum)
print("loss analytic        = %.8f" % loss_analytic)
print("loss MC (2e5 masks)  = %.8f" % loss_mc)
print("penalty p/(1-p)*sum(w_i x_i)^2 = %.8f" % penalty)

# ----------------------------------------------------------------------
# 3) relative noise std sqrt(p/(1-p))
# ----------------------------------------------------------------------
print("\n== relative noise std sqrt(p/(1-p)) ==")
ps = np.array([0.1, 0.2, 0.5, 0.8, 0.9])
for q in ps:
    m = (rng.random(200000) >= q).astype(float)
    rel = np.std(m / (1.0 - q))
    print("p=%.1f  theory=%.6f  MC=%.6f" % (q, np.sqrt(q / (1 - q)), rel))

# ----------------------------------------------------------------------
# 4) nonlinear network: is the test-time ensemble the full network?
# ----------------------------------------------------------------------
d2, hidden = 8, 32
W1 = rng.normal(size=(hidden, d2)) / np.sqrt(d2)
b1 = 0.1 * rng.normal(size=hidden)
W2 = rng.normal(size=(1, hidden)) / np.sqrt(hidden)
x2 = rng.normal(size=d2)


def net(u):
    return np.tanh(u @ W1.T + b1) @ W2.T


full_out = net(x2)[0]
print("\n== nonlinear test-time ensemble ==")
gaps = {}
for q in [0.1, 0.3, 0.5, 0.7]:
    m = (rng.random((60000, d2)) >= q).astype(float)
    ens = net(x2 * m / (1.0 - q)).mean()
    gaps[q] = abs(ens - full_out) / abs(full_out)
    print("p=%.1f  ensemble=%.8f  full=%.8f  rel gap=%.3e"
          % (q, ens, full_out, gaps[q]))

# linear control: gap must vanish
Wl = rng.normal(size=(1, d2)) / np.sqrt(d2)
lin = lambda u: (u @ Wl.T)
lin_gap = {}
for q in [0.1, 0.5]:
    m = (rng.random((60000, d2)) >= q).astype(float)
    ens = lin(x2 * m / (1.0 - q)).mean()
    lin_gap[q] = abs(ens - lin(x2)[0]) / abs(lin(x2)[0])
    print("linear p=%.1f  rel gap=%.3e" % (q, lin_gap[q]))

# ----------------------------------------------------------------------
# 5) averaging K masks
# ----------------------------------------------------------------------
print("\n== variance of K-mask average ==")
reps = 20000
Ks = np.array([1, 4, 16, 64])
q = 0.5
m = (rng.random((reps, Ks.max(), d2)) >= q).astype(float)
u = x2 * m / (1.0 - q)
out = net(u)  # (reps, K, 1)
stds = []
for K in Ks:
    avg = out[:, :K, :].mean(axis=1)
    stds.append(avg.std())
stds = np.array(stds)
print("K   std        ratio to K=1   1/sqrt(K)")
for K, s in zip(Ks, stds):
    print("%3d %.8f  %.6f      %.6f"
          % (K, s, s / stds[0], 1 / np.sqrt(K)))

# ----------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

ax = axes[0]
grid = np.linspace(0.02, 0.95, 200)
ax.plot(grid, np.sqrt(grid / (1 - grid)), "k-", lw=2,
        label=r"$\sqrt{p/(1-p)}$")
ax.plot(ps, [np.std((rng.random(200000) >= qq) / (1 - qq)) for qq in ps],
        "o", ms=6, label="Monte Carlo")
ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.set_xlabel("drop probability p")
ax.set_ylabel("relative std of a unit")
ax.set_title("inverted dropout: unbiased, noisy")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
idx = np.arange(d)
ax.bar(idx - 0.2, (w * xin) ** 2, width=0.4, label=r"$(w_i x_i)^2$")
ax.bar(idx + 0.2, (w * xin) ** 2 * p / (1 - p), width=0.4,
       label=r"dropout penalty")
ax.set_xlabel("unit index")
ax.set_ylabel("contribution to loss")
ax.set_title("data-dependent diagonal penalty")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ax.loglog(Ks, stds, "o-", label="MC ensemble")
ax.loglog(Ks, stds[0] / np.sqrt(Ks), "k--", lw=1,
          label=r"$1/\sqrt{K}$")
ax.set_xlabel("number of averaged masks K")
ax.set_ylabel("std of averaged output")
ax.set_title("ensemble variance shrinks as 1/K")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
outpath = os.path.join(HERE, "fig_05_08_dropout.png")
plt.savefig(outpath, dpi=150)
print("\nsaved", outpath)
