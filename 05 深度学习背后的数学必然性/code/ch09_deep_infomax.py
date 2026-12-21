"""Deep INFOMAX: mutual information, its JS upper bound, and negative sampling
(spaces 6024)

Deep INFOMAX maximizes I(X;Z) while matching the aggregate posterior to a
prior.  Because I(X;Z) is unbounded, the paper replaces it by the bounded
JS divergence and estimates that divergence with a binary classifier
(positive / negative pairs).  The script checks:

  1) the prior-matching identity E_x KL(p(z|x)||q) = I + KL(p(z)||q);
  2) the JS form equals the negative-sampling cross-entropy;
  3) the standard error of the estimate scales as 1/sqrt(B).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(4)
K, M = 6, 8
px = np.ones(K) / K
q = np.ones(M) / M


def softmax_rows(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def model(seed_scale=1.0):
    return softmax_rows(seed_scale * np.random.randn(K, M))


def quantities(P):
    pz = px @ P
    I = np.sum(px[:, None] * P * np.log(P / pz[None, :]))
    EKL = np.sum(px[:, None] * P * np.log(P / q[None, :]))
    KL = np.sum(pz * np.log(pz / q))
    return I, EKL, KL, pz


P = model(1.3)
I, EKL, KL, pz = quantities(P)
print("== prior matching ==")
print(f"I(X;Z) = {I:.12f}")
print(f"E_x KL(p(z|x)||q) = {EKL:.12f}")
print(f"KL(p(z)||q) = {KL:.12f}")
print(f"identity residual |EKL-I-KL| = {abs(EKL-I-KL):.2e}")

# joint and product distributions over (x,z)
Pj = px[:, None] * P
Qj = px[:, None] * pz[None, :]
Pj_f, Qj_f = Pj.ravel(), Qj.ravel()
m = 0.5 * (Pj_f + Qj_f)
JS = 0.5 * np.sum(Pj_f * np.log(Pj_f / m)) + 0.5 * np.sum(Qj_f * np.log(Qj_f / m))

Topt = np.log(Pj_f / Qj_f)
sig = 1 / (1 + np.exp(-Topt))
bce = np.sum(Pj_f * np.log(sig) + Qj_f * np.log(1 - sig)) + np.log(4)
print("\n== JS and negative sampling ==")
print(f"JS = {JS:.10f}, 0.5*log2 = {0.5*np.log(2):.10f}")
print(f"2*JS = {2*JS:.10f}, BCE+log4 = {bce:.10f}, "
      f"|err| = {abs(2*JS-bce):.2e}")
print(f"max |T* - log(p(z|x)/p(z))| = "
      f"{np.max(np.abs(Topt.reshape(K,M) - np.log(P/pz[None,:]))):.2e}")

# --- many random models: I vs JS ---
Is, JSs, BCEs = [], [], []
for _ in range(200):
    Pi = model(1.5)
    Ii, _, _, pzi = quantities(Pi)
    Pji = (px[:, None] * Pi).ravel()
    Qji = (px[:, None] * pzi[None, :]).ravel()
    mi = 0.5 * (Pji + Qji)
    jsi = 0.5 * np.sum(Pji * np.log(Pji / mi)) + 0.5 * np.sum(Qji * np.log(Qji / mi))
    Ti = np.log(Pji / Qji)
    si = 1 / (1 + np.exp(-Ti))
    bcei = np.sum(Pji * np.log(si) + Qji * np.log(1 - si)) + np.log(4)
    Is.append(Ii)
    JSs.append(jsi)
    BCEs.append(bcei)
Is, JSs, BCEs = np.array(Is), np.array(JSs), np.array(BCEs)
print(f"\nJS max over 200 models = {JSs.max():.6f} "
      f"(bound {0.5*np.log(2):.6f})")

# --- standard error of the negative-sampling estimate ---
sigP = 1 / (1 + np.exp(-Topt))
lp = np.log(sigP)
lq = np.log(1 - sigP)
var_p = np.sum(Pj_f * (lp - np.sum(Pj_f * lp)) ** 2)
var_q = np.sum(Qj_f * (lq - np.sum(Qj_f * lq)) ** 2)
print("\n== standard error of the estimate ==")
ses = {}
for B in [1000, 4000, 16000]:
    se = np.sqrt(var_p / B + var_q / B)
    ses[B] = se
    print(f"B={B:5d}: SE={se:.8f}")
print(f"SE(1000)/SE(4000) = {ses[1000]/ses[4000]:.6f} (sqrt(4)=2)")
hw = 16
print(f"local MI with hw=16: effective B x{1+hw}, "
      f"SE ratio = {1/np.sqrt(1+hw):.6f}")

# --- plot ---
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
ax = axes[0]
ax.scatter(Is, JSs, s=8, alpha=0.6)
ax.axhline(0.5 * np.log(2), color="r", ls="--", label=r"$\frac{1}{2}\log 2$")
ax.set_xlabel(r"$I(X;Z)$")
ax.set_ylabel(r"$\mathrm{JS}$")
ax.set_title("JS tracks MI but is bounded")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.scatter(2 * JSs, BCEs, s=8, alpha=0.6, label="models")
lim = [min(2 * JSs.min(), BCEs.min()), max(2 * JSs.max(), BCEs.max())]
ax.plot(lim, lim, "k--", lw=1, label="identity")
ax.set_xlabel(r"$2\,\mathrm{JS}$")
ax.set_ylabel("BCE + log4")
ax.set_title("negative sampling is exact")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
Bs = np.array([250, 500, 1000, 2000, 4000, 8000, 16000])
SEs = np.array([np.sqrt(var_p / B + var_q / B) for B in Bs])
ax.loglog(Bs, SEs, "o-", lw=2, label="SE")
ax.loglog(Bs, SEs[0] * np.sqrt(Bs[0] / Bs), "--", lw=1, label=r"$B^{-1/2}$")
ax.set_xlabel("batch size B")
ax.set_ylabel("standard error")
ax.set_title("negative sampling variance")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_05_09_deep_infomax.png", dpi=150)
print("\nsaved fig_05_09_deep_infomax.png")
