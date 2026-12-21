"""Better loss for sentiment classification: a margin-gated cross entropy
(spaces 4293)

With theta(t) = (sign(t)+1)/2 and margin m,
    lambda(y,p) = 1 - theta(y-m) theta(p-m) - theta(1-m-y) theta(1-m-p),
    L_new = lambda(y,p) * [-y log p - (1-y) log(1-p)].
So for y=1 the sample is switched off once p>m, and for y=0 once p<1-m;
the gradient dL/dz = lambda * (p-y) is exactly gated.
The script checks:
  1) the gate table and a finite-difference gradient test;
  2) the discontinuity of the gated loss at p=m;
  3) logistic regression on two Gaussians: accuracy, mean confidence,
     gated fraction and weight norm for CE vs the gated loss;
  4) the zero-loss region is an open set (no unique minimizer).
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20260820)
HERE = os.path.dirname(os.path.abspath(__file__))

m = 0.6


def theta(t):
    return 0.5 * (np.sign(t) + 1.0)


def gate(y, p):
    return (1.0 - theta(y - m) * theta(p - m)
            - theta(1.0 - m - y) * theta(1.0 - m - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------
# 1) gate table and gradient test
# ----------------------------------------------------------------------
print("== gate table (y=1, m=0.6) ==")
for p in [0.2, 0.4, 0.6, 0.8, 0.95]:
    ce = -np.log(p)
    print("p=%.2f  lambda=%.1f  CE=%.6f  gated loss=%.6f"
          % (p, gate(1.0, p), ce, gate(1.0, p) * ce))

print("\n== finite-difference gradient (y=1) ==")
for p in [0.3, 0.7]:
    z0 = np.log(p / (1 - p))
    h = 1e-6
    num = (gate(1.0, sigmoid(z0 + h)) *
           (-np.log(sigmoid(z0 + h)))
           - gate(1.0, sigmoid(z0 - h)) *
           (-np.log(sigmoid(z0 - h)))) / (2 * h)
    ana = gate(1.0, p) * (p - 1.0)
    print("p=%.1f  numeric=%.8f  lambda*(p-y)=%.8f  diff=%.2e"
          % (p, num, ana, abs(num - ana)))

# ----------------------------------------------------------------------
# 2) discontinuity at p=m
# ----------------------------------------------------------------------
print("\n== jump at the margin ==")
print("p->m^-: loss=%.8f   p->m^+: loss=%.8f   jump=%.8f"
      % (-np.log(m), 0.0, -np.log(m)))

# ----------------------------------------------------------------------
# 3) logistic regression: CE vs gated loss
# ----------------------------------------------------------------------
Ntr, Nte = 300, 400
mu_p, mu_n = np.array([1.2, 0.8]), np.array([-1.2, -0.8])
Xtr = np.vstack([mu_p + 0.6 * rng.normal(size=(Ntr, 2)),
                 mu_n + 0.6 * rng.normal(size=(Ntr, 2))])
ytr = np.r_[np.ones(Ntr), np.zeros(Ntr)]
Xte = np.vstack([mu_p + 0.6 * rng.normal(size=(Nte, 2)),
                 mu_n + 0.6 * rng.normal(size=(Nte, 2))])
yte = np.r_[np.ones(Nte), np.zeros(Nte)]


def bce(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def train(X, y, mode, steps=3000, lr=0.5):
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        if mode == "ce":
            g = (p - y)
        else:
            g = gate(y, p) * (p - y)
        w -= lr * (X.T @ g) / len(y)
        b -= lr * g.mean()
    return w, b


for mode in ["ce", "gated"]:
    w, b = train(Xtr, ytr, mode)
    ptr = sigmoid(Xtr @ w + b)
    pte = sigmoid(Xte @ w + b)
    acc_tr = np.mean((ptr > 0.5) == ytr)
    acc_te = np.mean((pte > 0.5) == yte)
    g = gate(ytr, ptr)
    print("\n== %s ==" % mode)
    print("||w||=%.6f  b=%.6f" % (np.linalg.norm(w), b))
    print("train acc=%.4f  test acc=%.4f" % (acc_tr, acc_te))
    print("mean p on positives=%.6f  on negatives=%.6f"
          % (pte[yte == 1].mean(), pte[yte == 0].mean()))
    print("gated fraction on train=%.4f" % np.mean(g == 0))

# ----------------------------------------------------------------------
# 4) the zero-loss region is an open set (separable data)
# ----------------------------------------------------------------------
print("\n== zero-loss region (separable data) ==")
Xsep = np.vstack([np.array([2.0, 2.0]) + 0.3 * rng.normal(size=(100, 2)),
                  np.array([-2.0, -2.0]) + 0.3 * rng.normal(size=(100, 2))])
ysep = np.r_[np.ones(100), np.zeros(100)]
w_g, b_g = train(Xsep, ysep, "gated")
p = sigmoid(Xsep @ w_g + b_g)
print("gated loss at solution = %.8f  (gated frac %.4f)"
      % (np.mean(gate(ysep, p) * bce(p, ysep)),
         np.mean(gate(ysep, p) == 0)))
for s in [1.0, 1.5, 2.0, 5.0, 10.0]:
    ps = sigmoid(Xsep @ (s * w_g) + s * b_g)
    print("scale s=%.1f: loss=%.8f  mean p_pos=%.6f"
          % (s, np.mean(gate(ysep, ps) * bce(ps, ysep)),
             ps[ysep == 1].mean()))
hits = 0
trials = 2000
for _ in range(trials):
    d = rng.normal(size=2)
    d *= 0.05 / np.linalg.norm(d)
    ps = sigmoid(Xsep @ (w_g + d) + b_g)
    if np.mean(gate(ysep, ps) == 0) == 1.0:
        hits += 1
print("small perturbations keeping zero loss: %d / %d" % (hits, trials))
w_c, b_c = train(Xsep, ysep, "ce")
pc = sigmoid(Xsep @ w_c + b_c)
print("gated loss at the CE solution = %.8f  (||w||=%.4f)"
      % (np.mean(gate(ysep, pc) * bce(pc, ysep)), np.linalg.norm(w_c)))

# ----------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------
pp = np.linspace(1e-4, 1 - 1e-4, 2000)
ce_curve = -np.log(pp)
gate_curve = np.array([gate(1.0, q) for q in pp]) * ce_curve
focal = -(1 - pp) ** 2 * np.log(pp)

fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

ax = axes[0]
ax.plot(pp, ce_curve, "b--", label="cross entropy")
ax.plot(pp, gate_curve, "r-", lw=2, label="margin-gated CE")
ax.plot(pp, focal, "g:", label=r"focal ($\gamma=2$)")
ax.axvline(m, color="gray", ls=":", lw=1)
ax.set_xlabel("predicted probability p (y=1)")
ax.set_ylabel("loss")
ax.set_title(r"loss is switched off at $p=m=0.6$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
gamma = 2.0
focal_grad = (gamma * pp * (1 - pp) ** gamma * np.log(pp)
              - (1 - pp) ** (gamma + 1))
ax.plot(pp, pp - 1.0, "b--", label=r"CE: $p-1$")
ax.plot(pp, np.array([gate(1.0, q) for q in pp]) * (pp - 1.0), "r-", lw=2,
        label=r"gated: $\lambda(p)(p-1)$")
ax.plot(pp, focal_grad, "g:", label=r"focal ($\gamma=2$)")
ax.axhline(0.0, color="gray", lw=1)
ax.axvline(m, color="gray", ls=":", lw=1)
ax.set_xlabel("predicted probability p (y=1)")
ax.set_ylabel(r"$dL/dz$")
ax.set_title("gradient disappears past the margin")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
w1, b1 = train(Xtr, ytr, "ce")
w2, b2 = train(Xtr, ytr, "gated")
p1 = sigmoid(Xte @ w1 + b1)
p2 = sigmoid(Xte @ w2 + b2)
labels = ["mean p\n(pos)", "mean p\n(neg)", "test acc"]
ce_vals = [p1[yte == 1].mean(), p1[yte == 0].mean(),
           np.mean((p1 > 0.5) == yte)]
gd_vals = [p2[yte == 1].mean(), p2[yte == 0].mean(),
           np.mean((p2 > 0.5) == yte)]
xx = np.arange(3)
ax.bar(xx - 0.2, ce_vals, width=0.4, label="CE")
ax.bar(xx + 0.2, gd_vals, width=0.4, label="gated CE")
ax.set_xticks(xx)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_title("same accuracy, lower confidence")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
outpath = os.path.join(HERE, "fig_05_08_sentiment_loss.png")
plt.savefig(outpath, dpi=150)
print("\nsaved", outpath)
