"""
LoRA-GA: align the first SGD step of LoRA with full fine-tuning.

W = (W0 - A0 B0) + A B,  A in R^{n x r}, B in R^{r x m}.
With one SGD step, W1 - W0 = -eta (A0 A0^T G + G B0^T B0) + O(eta^2).
LoRA-GA picks A0 = U[:, :r], B0 = V[r:2r, :] from G = U S V^T,
which keeps the top-2r singular directions of G.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
np.random.seed(42)

out_dir = os.path.dirname(os.path.abspath(__file__))

n = m = 64
r = 8
eta = 0.05

# Synthetic gradient with geometrically decaying singular values
spectrum = 0.85 ** np.arange(min(n, m))
U, _ = np.linalg.qr(rng.normal(size=(n, n)))
V, _ = np.linalg.qr(rng.normal(size=(m, m)))
G = U @ np.diag(spectrum) @ V.T

def rel_error(x, ref):
    return np.linalg.norm(x - ref) / np.linalg.norm(ref)

def lora_first_step(A0, B0):
    """Return W1 - W0 for one SGD step starting from (A0, B0)."""
    A1 = A0 - eta * (G @ B0.T)
    B1 = B0 - eta * (A0.T @ G)
    return -A0 @ B0 + A1 @ B1

full_step = -eta * G

# --- LoRA-GA initialization: top-r left singular vectors + rows r:2r of V ---
A_ga = U[:, :r].copy()
B_ga = V[:, r:2 * r].T.copy()
step_ga = lora_first_step(A_ga, B_ga)

# --- Vanilla LoRA: random orthonormal A, zero B ---
A_van = np.linalg.qr(rng.normal(size=(n, r)))[0]
B_van = np.zeros((r, m))
step_van = lora_first_step(A_van, B_van)

err_ga = rel_error(step_ga, full_step)
err_van = rel_error(step_van, full_step)

# First-order prediction for LoRA-GA: keep top-2r singular components
proj = A_ga @ A_ga.T @ G + G @ B_ga.T @ B_ga
err_ga_first_order = rel_error(-eta * proj, full_step)

# Theoretical tail energy for the geometric spectrum
tail = np.sum(spectrum[2 * r:] ** 2) / np.sum(spectrum ** 2)
print("=== LoRA-GA: first-step alignment ===")
print(f"relative error, vanilla LoRA (B0=0) : {err_van:.6f}")
print(f"relative error, LoRA-GA (actual step): {err_ga:.6f}")
print(f"relative error, LoRA-GA (1st order) : {err_ga_first_order:.6f}")
print(f"theoretical tail sqrt(energy)       : {np.sqrt(tail):.6f}")

# --- Scale analysis: A0 -> lam*A0, B0 -> lam*B0, both terms scale as lam^2 ---
P = proj
lam2_opt = np.trace(P.T @ G) / np.trace(P.T @ P)
lam_opt = np.sqrt(lam2_opt)
err_at_lam = rel_error(-eta * lam2_opt * P, full_step)
print(f"optimal init scale lambda           : {lam_opt:.6f}")
print(f"relative error at optimal scale     : {err_at_lam:.6f}")
print(f"relative error at lambda=1          : {rel_error(-eta * P, full_step):.6f}")

# --- Rank sweep ---
ranks = [2, 4, 8, 16, 24]
errs_ga, errs_van = [], []
for rr in ranks:
    Ag = U[:, :rr].copy()
    Bg = V[:, rr:2 * rr].T.copy()
    errs_ga.append(rel_error(lora_first_step(Ag, Bg), full_step))
    Av = np.linalg.qr(rng.normal(size=(n, rr)))[0]
    Bv = np.zeros((rr, m))
    errs_van.append(rel_error(lora_first_step(Av, Bv), full_step))

print("\nrank   LoRA-GA      vanilla")
for rr, eg, ev in zip(ranks, errs_ga, errs_van):
    print(f"{rr:>4d}   {eg:.6f}     {ev:.6f}")

# --- Plot ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

labels = ["vanilla\n(B0=0)", "LoRA-GA\n(actual)", "LoRA-GA\n(1st order)"]
vals = [err_van, err_ga, err_ga_first_order]
bars = axes[0].bar(labels, vals, color=["#8c8c8c", "#2b6cb0", "#63b3ed"])
for b, v in zip(bars, vals):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                 ha="center", fontsize=9)
axes[0].set_ylabel("relative error of W1")
axes[0].set_title(f"First-step alignment (n=m={n}, r={r})")
axes[0].set_ylim(0, 1.1)
axes[0].grid(True, alpha=0.3, axis="y")

axes[1].plot(ranks, errs_ga, "o-", color="#2b6cb0", label="LoRA-GA")
axes[1].plot(ranks, errs_van, "s--", color="#8c8c8c", label="vanilla (B0=0)")
axes[1].set_xlabel("rank r")
axes[1].set_ylabel("relative error of W1")
axes[1].set_title("Residual vs rank (LoRA-GA keeps top-2r)")
axes[1].set_yscale("log")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_20_lora_align1.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nsaved figure: {fig_path}")
