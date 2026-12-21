"""Seq2seq title generation: a vocabulary prior and beam pruning
(spaces 5861)

Two mathematical facts behind the engineering recipe:

  1) averaging logits is geometric pooling, not arithmetic averaging:
        softmax((z + s*chi + t)/2) ∝ sqrt(p) * exp((s*chi + t)/2);
     softmax is shift invariant, so a constant t is unidentifiable;
  2) beam search is top-k pruning of the exact sequence search: greedy is
     k=1, exhaustive is k=|V|, and k can change the argmax.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(6)
V = 4
tokens = ["A", "B", "C", "D"]
T = 3


def softmax(a):
    a = np.asarray(a, dtype=float)
    e = np.exp(a - a.max())
    return e / e.sum()


def step_dist(prefix):
    """Conditional next-token distribution p(y_t | prefix)."""
    if prefix == "":
        return np.array([0.40, 0.35, 0.20, 0.05])
    if prefix == "A":
        return np.array([0.20, 0.80, 0.00, 0.00])
    if prefix == "B":
        return np.array([0.00, 0.00, 0.99, 0.01])
    if prefix == "AB":
        return np.array([0.00, 0.00, 0.00, 1.00])
    if prefix == "BC":
        return np.array([1.00, 0.00, 0.00, 0.00])
    return np.ones(V) / V


# --- exact enumeration, greedy and beam ---
paths = {}
for a in range(V):
    for b in range(V):
        for c in range(V):
            s = tokens[a] + tokens[b] + tokens[c]
            p = (step_dist("")[a] * step_dist(tokens[a])[b]
                 * step_dist(tokens[a] + tokens[b])[c])
            paths[s] = p
best = max(paths, key=paths.get)

prefix, greedy = "", ""
gp = 1.0
for _ in range(T):
    d = step_dist(prefix)
    j = int(np.argmax(d))
    greedy += tokens[j]
    gp *= d[j]
    prefix = greedy


def beam(k):
    beams = [("", 1.0)]
    for _ in range(T):
        cand = []
        for pref, prob in beams:
            d = step_dist(pref)
            for j in range(V):
                cand.append((pref + tokens[j], prob * d[j]))
        cand.sort(key=lambda t: -t[1])
        beams = cand[:k]
    return beams[0]


print("== greedy vs beam vs exact ==")
print(f"exact best = {best}, p = {paths[best]:.8f}")
print(f"greedy     = {greedy}, p = {gp:.8f}")
for k in [1, 2, 3]:
    s, p = beam(k)
    print(f"beam k={k}   = {s}, p = {p:.8f}, exact={s == best}")

# --- logit pooling ---
p = np.array([0.50, 0.20, 0.15, 0.10, 0.05])
chi = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
s, t = 2.0, np.array([0.10, -0.20, 0.30, 0.00, 0.05])
z = np.log(p)
pp = softmax((z + s * chi + t) / 2)
geo = np.sqrt(p) * np.exp((s * chi + t) / 2)
geo = geo / geo.sum()
ari = 0.5 * (p + softmax(s * chi + t))
print("\n== logit averaging is geometric pooling ==")
print(f"max |softmax((z+s*chi+t)/2) - geometric| = {np.max(np.abs(pp-geo)):.2e}")
tv_geo = 0.5 * np.sum(np.abs(pp - p))
tv_ari = 0.5 * np.sum(np.abs(ari - p))
print(f"TV(geometric, p) = {tv_geo:.6f}")
print(f"TV(arithmetic, p) = {tv_ari:.6f}")
print(f"H(p) = {-(p*np.log(p)).sum():.6f}, "
      f"H(geometric) = {-(pp*np.log(pp)).sum():.6f}")

# shift invariance
pp_shift = softmax((z + s * chi + t + 3.7) / 2)
print(f"shift invariance: max|p'(t+c)-p'(t)| = {np.max(np.abs(pp_shift-pp)):.2e}")

# odds ratio
odds_shift = np.log(pp[0] / pp[2]) - np.log(p[0] / p[2])
expected_shift = (s + t[0] - t[2]) / 2 - 0.5 * np.log(p[0] / p[2])
print(f"log-odds shift for in-vocab vs out-vocab = {odds_shift:.6f}")
print(f"decomposition = {((s+t[0]-t[2])/2):.6f} - 0.5*log(p1/p3) "
      f"= {expected_shift:.6f}")
print(f"max |geometric - arithmetic| = {np.max(np.abs(pp-ari)):.6f}")

# --- beam complexity ---
Vb, Tb, kb = 10, 8, 5
beam_evals = kb * Vb * Tb
exhaustive = Vb ** Tb
print("\n== beam search complexity ==")
print(f"|V|={Vb}, T={Tb}, k={kb}: beam evaluations = {beam_evals}")
print(f"exhaustive = {exhaustive:.0f}, ratio = {beam_evals/exhaustive:.3e}")

# --- plot ---
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
ax = axes[0]
labels = ["greedy", "beam2", "exact"]
vals = [gp, beam(2)[1], paths[best]]
ax.bar(labels, vals)
ax.set_ylabel("sequence probability")
ax.set_title("greedy fails, beam k=2 recovers")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
idx = np.arange(len(p))
ax.plot(idx - 0.2, p, "o-", label="original p")
ax.plot(idx, pp, "s-", label="geometric (logit avg)")
ax.plot(idx + 0.2, ari, "^--", label="arithmetic")
ax.set_xticks(idx)
ax.set_xticklabels(["w1", "w2", "w3", "w4", "w5"])
ax.set_ylabel("probability")
ax.set_title("logit averaging is not probability averaging")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ss = np.linspace(-2, 4, 200)
shifts, ents = [], []
for sv in ss:
    pv = softmax((z + sv * chi + t) / 2)
    shifts.append(np.log(pv[0] / pv[2]) - np.log(p[0] / p[2]))
    ents.append(-(pv * np.log(pv)).sum())
ax.plot(ss, shifts, lw=2, label="log-odds shift")
ax.plot(ss, ents, lw=2, ls="--", label="entropy")
ax.set_xlabel("prior strength s")
ax.set_title("the prior is a multiplicative bias")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_01_title_prior.png", dpi=150)
print("\nsaved fig_07_01_title_prior.png")
