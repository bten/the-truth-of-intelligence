"""
LoRA+: the two low-rank factors A and B are intrinsically asymmetric.

Under SignSGD, the loss contributions of A and B are
    dL_A ~ eta_A * ||G B^T||_1,   dL_B ~ eta_B * ||A^T G||_1.
Equal contribution plus numerical stability of XA and XAB gives
    eta_B / eta_A ~ (n/m) * sqrt(n/r)   ( ~ sqrt(n) when m=n, r=O(1) ).
The Hessian scales as cur_A/cur_B ~ n/r, explaining why B must move faster.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(2024)
np.random.seed(2024)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ---------------- Part 1: Hessian / gradient scale estimates ----------------
n, m, r, b = 64, 64, 4, 64
X = rng.normal(size=(b, n)) / np.sqrt(n)
A = rng.normal(size=(n, r)) / np.sqrt(n)
B = rng.normal(size=(r, m)) / np.sqrt(r)

# analytic average Hessian scale (Kronecker structure of the quadratic loss)
curv_A = np.trace(B @ B.T) * np.trace(X.T @ X) / (n * r)
curv_B = np.trace(X.T @ X @ A @ A.T) / r
print("=== LoRA+: Hessian scaling ===")
print(f"mean curvature w.r.t. A              : {curv_A:.6f}")
print(f"mean curvature w.r.t. B              : {curv_B:.6f}")
print(f"curvature ratio cur_A / cur_B        : {curv_A / curv_B:.6f}")
print(f"predicted n/r                        : {n / r:.6f}")
print(f"predicted (n/m)*sqrt(n/r)            : {(n / m) * np.sqrt(n / r):.6f}")

# ---------------- Part 2: learning-rate ratio sweep ----------------
A_star = rng.normal(size=(n, r)) / np.sqrt(n)
B_star = rng.normal(size=(r, m)) / np.sqrt(r)
Y = X @ (A_star @ B_star)

def loss(A_, B_):
    return 0.5 * np.sum((X @ A_ @ B_ - Y) ** 2)

def train(ratio, steps=300, lr_A=0.001):
    """Full-batch SignSGD (beta1=beta2=0 limit of Adam)."""
    A_ = rng.normal(size=(n, r)) / np.sqrt(n)
    B_ = rng.normal(size=(r, m)) / np.sqrt(r)
    lr_B = lr_A * ratio
    for _ in range(steps):
        R = X @ A_ @ B_ - Y
        G_A = X.T @ R @ B_.T
        G_B = A_.T @ X.T @ R
        A_ = A_ - lr_A * np.sign(G_A)
        B_ = B_ - lr_B * np.sign(G_B)
    return loss(A_, B_)

ratios = [1, 2, 3, 4, 5, 6, 8, 12, 16]
losses = [train(lam) for lam in ratios]
best_idx = int(np.argmin(losses))
print("\n=== LoRA+: learning-rate ratio sweep ===")
print("ratio   final loss")
for lam, L in zip(ratios, losses):
    print(f"{lam:>5d}   {L:.6f}")
print(f"best ratio in sweep                  : {ratios[best_idx]}")
print(f"loss at ratio=1                      : {losses[0]:.6f}")
print(f"loss at best ratio                   : {losses[best_idx]:.6f}")

# fit a parabola in log(ratio) for a finer optimum estimate
logr = np.log(np.array(ratios, dtype=float))
coef = np.polyfit(logr, np.array(losses), 2)
best_logr = -coef[1] / (2 * coef[0])
print(f"parabolic optimum ratio              : {np.exp(best_logr):.6f}")

# ---------------- Plot ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

axes[0].bar(["curvature A", "curvature B"], [curv_A, curv_B],
            color=["#2b6cb0", "#63b3ed"])
for i, v in enumerate([curv_A, curv_B]):
    axes[0].text(i, v * 1.02, f"{v:.4f}", ha="center", fontsize=9)
axes[0].set_ylabel("mean Hessian eigenvalue")
axes[0].set_title(f"Hessian scale (cur_A/cur_B={curv_A/curv_B:.1f}, n/r={n/r:.1f})")
axes[0].grid(True, alpha=0.3, axis="y")

axes[1].plot(ratios, losses, "o-", color="#2b6cb0")
axes[1].axvline((n / m) * np.sqrt(n / r), color="#c53030", ls="--",
                label=r"theory $\sqrt{n/r}$")
axes[1].axvline(ratios[best_idx], color="#38a169", ls=":",
                label=f"best in sweep ({ratios[best_idx]})")
axes[1].set_xscale("log")
axes[1].set_xlabel(r"learning-rate ratio $\eta_B/\eta_A$")
axes[1].set_ylabel("final loss")
axes[1].set_title("Loss vs learning-rate ratio")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_20_lora_plus.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nsaved figure: {fig_path}")
