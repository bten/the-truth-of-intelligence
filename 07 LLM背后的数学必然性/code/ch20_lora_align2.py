"""
LoRA-Pro: align every SGD step of LoRA with full fine-tuning.

For W = W0 + A B with A in R^{n x r}, B in R^{r x m}, replace the
raw gradients (G B^T, A^T G) by

    H_A = G B^T (B B^T)^{-1} + A C
    H_B = (A^T A)^{-1} G (I - B^T (B B^T)^{-1} B) - C B

so that H_A B + A H_B is the best rank-r-projected version of G.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)
np.random.seed(7)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ---------------- Part 1: closed-form check ----------------
n, m, r = 32, 32, 8
A = rng.normal(size=(n, r))
B = rng.normal(size=(r, m))
G = rng.normal(size=(n, m))

BtB_inv = np.linalg.inv(B @ B.T)
AtA_inv = np.linalg.inv(A.T @ A)
P_B = B.T @ BtB_inv @ B          # row-space projector of B
P_A = A @ AtA_inv @ A.T          # column-space projector of A

HA = G @ B.T @ BtB_inv
HB = AtA_inv @ (A.T @ G) @ (np.eye(m) - P_B)
R = HA @ B + A @ HB - G
print("=== LoRA-Pro: closed-form check ===")
print(f"residual ||H_A B + A H_B - G||_F / ||G||_F : "
      f"{np.linalg.norm(R) / np.linalg.norm(G):.6f}")
print(f"optimality ||A^T R||_F                      : {np.linalg.norm(A.T @ R):.3e}")
print(f"optimality ||R B^T||_F                      : {np.linalg.norm(R @ B.T):.3e}")
print(f"residual equals ||(I-P_A)G(I-P_B)||_F / ||G||_F : "
      f"{np.linalg.norm((np.eye(n) - P_A) @ G @ (np.eye(m) - P_B)) / np.linalg.norm(G):.6f}")

# C-invariance: HA + A C, HB - C B
C = rng.normal(size=(r, r))
HA2 = HA + A @ C
HB2 = HB - C @ B
R2 = HA2 @ B + A @ HB2 - G
print(f"C-invariance: ||R_C - R_0||_F / ||G||_F     : "
      f"{np.linalg.norm(R2 - R) / np.linalg.norm(G):.3e}")

# Represented fraction of G by one LoRA-Pro step vs one vanilla step
pro_step = HA @ B + A @ HB
van_step = (G @ B.T) @ B + A @ (A.T @ G)
print(f"represented fraction, LoRA-Pro              : "
      f"{np.linalg.norm(pro_step) / np.linalg.norm(G):.6f}")
print(f"represented fraction, vanilla gradients     : "
      f"{np.linalg.norm(van_step) / np.linalg.norm(G):.6f}")
print(f"step residual ||pro_step - G|| / ||G||      : "
      f"{np.linalg.norm(pro_step - G) / np.linalg.norm(G):.6f}")
print(f"step residual ||van_step - G|| / ||G||      : "
      f"{np.linalg.norm(van_step - G) / np.linalg.norm(G):.6f}")

# ---------------- Part 2: trajectory comparison ----------------
n, m, r, b = 16, 16, 4, 64
X = rng.normal(size=(b, n)) / np.sqrt(n)
A_star = rng.normal(size=(n, r)) * 0.5
B_star = rng.normal(size=(r, m)) * 0.5
W_target = A_star @ B_star
Y = X @ W_target

W0 = np.zeros((n, m))
A0 = rng.normal(size=(n, r)) * 0.5
B0 = rng.normal(size=(r, m)) * 0.5
W_init = W0 + A0 @ B0

eta = 0.01
T = 600

def grad(W):
    return X.T @ (X @ W - Y)

def loss(W):
    return 0.5 * np.sum((X @ W - Y) ** 2)

# full fine-tuning
W_full = W_init.copy()
full_W, full_L = [], []
for _ in range(T):
    W_full = W_full - eta * grad(W_full)
    full_W.append(W_full.copy())
    full_L.append(loss(W_full))

# LoRA with raw gradients
A_v, B_v = A0.copy(), B0.copy()
van_W, van_L = [], []
for _ in range(T):
    Gt = grad(W0 + A_v @ B_v)
    G_A = Gt @ B_v.T
    G_B = A_v.T @ Gt
    A_v = A_v - eta * G_A
    B_v = B_v - eta * G_B
    van_W.append(W0 + A_v @ B_v)
    van_L.append(loss(W0 + A_v @ B_v))

# LoRA-Pro
A_p, B_p = A0.copy(), B0.copy()
pro_W, pro_L = [], []
for _ in range(T):
    Gt = grad(W0 + A_p @ B_p)
    BtB_inv = np.linalg.inv(B_p @ B_p.T)
    AtA_inv = np.linalg.inv(A_p.T @ A_p)
    P_B = B_p.T @ BtB_inv @ B_p
    H_A = Gt @ B_p.T @ BtB_inv
    H_B = AtA_inv @ (A_p.T @ Gt) @ (np.eye(m) - P_B)
    A_p = A_p - eta * H_A
    B_p = B_p - eta * H_B
    pro_W.append(W0 + A_p @ B_p)
    pro_L.append(loss(W0 + A_p @ B_p))

full_W = np.array(full_W)
van_W = np.array(van_W)
pro_W = np.array(pro_W)

dist_van = np.linalg.norm(van_W - full_W, axis=(1, 2)) / np.linalg.norm(full_W, axis=(1, 2))
dist_pro = np.linalg.norm(pro_W - full_W, axis=(1, 2)) / np.linalg.norm(full_W, axis=(1, 2))

print("\n=== LoRA-Pro: trajectory vs full fine-tuning ===")
print(f"final loss   full / vanilla / LoRA-Pro : "
      f"{full_L[-1]:.6f} / {van_L[-1]:.6f} / {pro_L[-1]:.6f}")
print(f"final relative weight distance, vanilla: {dist_van[-1]:.6f}")
print(f"final relative weight distance, LoRA-Pro: {dist_pro[-1]:.6f}")
print(f"mean  relative weight distance, vanilla: {dist_van.mean():.6f}")
print(f"mean  relative weight distance, LoRA-Pro: {dist_pro.mean():.6f}")

# ---------------- Plot ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(full_L, color="black", lw=2, label="full fine-tuning")
axes[0].plot(van_L, "--", color="#8c8c8c", label="vanilla LoRA")
axes[0].plot(pro_L, color="#2b6cb0", label="LoRA-Pro")
axes[0].set_xlabel("step")
axes[0].set_ylabel("loss")
axes[0].set_title("Loss trajectory")
axes[0].set_yscale("log")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(dist_van, "--", color="#8c8c8c", label="vanilla LoRA")
axes[1].plot(dist_pro, color="#2b6cb0", label="LoRA-Pro")
axes[1].set_xlabel("step")
axes[1].set_ylabel(r"$\|W_{lora}-W_{full}\|_F/\|W_{full}\|_F$")
axes[1].set_title("Distance to full fine-tuning")
axes[1].set_yscale("log")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_20_lora_align2.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nsaved figure: {fig_path}")
