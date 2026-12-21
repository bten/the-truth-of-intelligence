# -*- coding: utf-8 -*-
"""ch17_svd_autoencoder.py

核验 SVD（截断奇异值分解）与线性自编码器的等价性：
1. Eckart-Young：截断 SVD 是最优 rank-k 逼近，误差 = sqrt(sum_{i>k} sigma_i^2)；
2. 线性（无激活）自编码器用梯度下降训练，其重构误差收敛到 SVD 的最优值；
3. 编码器张成的子空间与前 k 个右奇异向量张成的子空间一致（主角度为 0）。

环境：Python 3.9，numpy + matplotlib。
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20170115)

# ----------------------------------------------------------------------------
# 数据：80 篇文章 x 50 个词，由 4 个潜在主题精确生成（秩恰好为 4）
# ----------------------------------------------------------------------------
m, n, r_true = 80, 50, 4
Z = rng.standard_normal((m, r_true))
scale = np.array([3.0, 1.5, 0.8, 0.4])
A = rng.standard_normal((r_true, n)) * scale[:, None]
X = Z @ A
X = X - X.mean(axis=0)                       # 自编码器与 PCA 都要求中心化

U, s, Vt = np.linalg.svd(X, full_matrices=False)


def rank_k_error(k):
    Xk = U[:, :k] @ np.diag(s[:k]) @ Vt[:k]
    return np.linalg.norm(X - Xk, "fro")


# Eckart-Young 恒等式：||X - X_k||_F^2 = sum_{i>k} sigma_i^2
ey_err = max(abs(rank_k_error(k) - np.sqrt(np.sum(s[k:] ** 2))) for k in range(1, 10))

# 随机 k 维子空间的最优投影（Eckart-Young 下界对照）
def random_subspace_error(k):
    Q, _ = np.linalg.qr(rng.standard_normal((n, k)))
    P = Q @ Q.T
    return np.linalg.norm(X - X @ P, "fro")


# ----------------------------------------------------------------------------
# 线性自编码器：X -> H = X C (k 维) -> X_hat = H D
# 即 X ≈ X C D，与文章中的 M ≈ M C D 同一约定；用 Adam 做全批量梯度下降
# ----------------------------------------------------------------------------
def train_linear_ae(k, iters=60000, lr=0.005):
    C = rng.standard_normal((n, k)) * 0.1
    D = rng.standard_normal((k, n)) * 0.1
    mC = np.zeros_like(C); vC = np.zeros_like(C)
    mD = np.zeros_like(D); vD = np.zeros_like(D)
    b1, b2, eps = 0.9, 0.999, 1e-8
    losses = []
    for it in range(1, iters + 1):
        H = X @ C
        R = X - H @ D
        loss = np.sum(R * R) / X.size
        gD = -2.0 * (H.T @ R) / X.size
        gC = -2.0 * (X.T @ R @ D.T) / X.size
        mC = b1 * mC + (1 - b1) * gC
        vC = b2 * vC + (1 - b2) * gC ** 2
        mD = b1 * mD + (1 - b1) * gD
        vD = b2 * vD + (1 - b2) * gD ** 2
        C -= lr * (mC / (1 - b1 ** it)) / (np.sqrt(vC / (1 - b2 ** it)) + eps)
        D -= lr * (mD / (1 - b1 ** it)) / (np.sqrt(vD / (1 - b2 ** it)) + eps)
        if it % 20 == 0 or it == 1:
            losses.append(loss)
    return C, D, np.array(losses)


k = 2
C, D, losses2 = train_linear_ae(k)
X_ae = (X @ C) @ D
ae_err = np.linalg.norm(X - X_ae, "fro")
svd_err = rank_k_error(k)
rand_err = random_subspace_error(k)

# 编码器输出（k 维编码）与 PCA 前 k 个得分张成的子空间比较。
# 注意：C 本身可混入 X 的零空间方向，这些方向不改变 X C，故应比较编码空间。
H2 = X @ C
Qh = np.linalg.qr(H2)[0]
U2 = U[:, :k]
cos_angles = np.linalg.svd(Qh.T @ U2, compute_uv=False)
cos_angles = np.clip(cos_angles, -1.0, 1.0)
max_angle_deg = np.degrees(np.arccos(np.min(np.abs(cos_angles))))

# k = 4 时应当精确重构（数据秩恰为 4）
C4, D4, losses4 = train_linear_ae(4)
ae_err4 = np.linalg.norm(X - (X @ C4) @ D4, "fro")
svd_err4 = rank_k_error(4)
H4 = X @ C4
Qh4 = np.linalg.qr(H4)[0]
U4 = U[:, :4]
cos_angles4 = np.linalg.svd(Qh4.T @ U4, compute_uv=False)
max_angle4_deg = np.degrees(np.arccos(np.min(np.abs(cos_angles4))))

# 张成子空间的重构一致性：比较两个 rank-k 重构矩阵
X_svd2 = U[:, :k] @ np.diag(s[:k]) @ Vt[:k]
rel_recon_diff = np.linalg.norm(X_ae - X_svd2, "fro") / np.linalg.norm(X_svd2, "fro")

# 压缩比
compress_before = m * n
compress_after = (m + n) * k

print("=== ch17_svd_autoencoder.py ===")
print("[奇异值] " + ", ".join("%.4f" % v for v in s[:8]))
print("[Eckart-Young] max |sqrt(sum sigma_i^2) - ||X-X_k||_F| = %.3e" % ey_err)
print("[k=2] SVD 最优误差 = %.6f, 随机子空间误差 = %.6f, 自编码器误差 = %.6f"
      % (svd_err, rand_err, ae_err))
print("[k=4] SVD 误差 = %.3e, 自编码器误差 = %.3e" % (svd_err4, ae_err4))
print("[子空间] k=2 最大主角度 = %.3e 度, k=4 最大主角度 = %.3e 度"
      % (max_angle_deg, max_angle4_deg))
print("[重构] AE 与截断 SVD 重构的相对差 = %.3e" % rel_recon_diff)
print("[压缩] mn = %d, (m+n)k = %d, 压缩比 = %.3f" % (compress_before, compress_after,
                                                     compress_before / compress_after))
print("[损失] AE k=2: 初始 %.6f -> 最终 %.6f (SVD 最优 %.6f)"
      % (losses2[0], losses2[-1], svd_err ** 2 / X.size))

# ----------------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))

ax = axes[0, 0]
ax.semilogy(np.arange(1, len(s) + 1), s, "o-", color="navy", ms=4, lw=1.6)
ax.axvline(r_true + 0.5, color="crimson", ls="--", lw=1.5, label="真实秩 $r=4$")
ax.set_title("奇异值谱：4 个主方向 + 噪声尾巴", fontsize=12)
ax.set_xlabel("序号 $i$", fontsize=11)
ax.set_ylabel("奇异值 $\\sigma_i$", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, which="both")

ax = axes[0, 1]
ks = np.arange(1, 9)
svd_curve = [rank_k_error(int(kk)) for kk in ks]
rand_curve = [random_subspace_error(int(kk)) for kk in ks]
ax.plot(ks, svd_curve, "o-", color="navy", lw=2, label="截断 SVD（最优）")
ax.plot(ks, rand_curve, "s--", color="darkorange", lw=1.8, label="随机子空间投影")
ax.scatter([2], [ae_err], color="crimson", zorder=5, s=70, label="线性自编码器 $k=2$")
ax.set_title("Eckart-Young：SVD 是最优低秩逼近", fontsize=12)
ax.set_xlabel("保留秩 $k$", fontsize=11)
ax.set_ylabel("Frobenius 重构误差", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
ax.semilogy(losses2, color="crimson", lw=2, label="自编码器 $k=2$")
ax.semilogy(losses4, color="seagreen", lw=2, label="自编码器 $k=4$")
ax.axhline(svd_err ** 2 / X.size, color="navy", ls="--", lw=1.5, label="SVD 最优 $k=2$")
ax.set_title("梯度下降收敛到 SVD 的最优重构误差", fontsize=12)
ax.set_xlabel("记录点（每 20 步）", fontsize=11)
ax.set_ylabel("均方误差", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, which="both")

ax = axes[1, 1]
ax.plot(np.arange(1, k + 1), np.abs(cos_angles), "o-", color="steelblue", lw=2,
        label="$k=2$")
ax.plot(np.arange(1, 5), np.abs(cos_angles4), "s--", color="seagreen", lw=2,
        label="$k=4$")
ax.axhline(1.0, color="crimson", ls="--", lw=1.2)
ax.set_ylim(0.9, 1.005)
ax.set_title("编码与 PCA 得分空间的主角度余弦", fontsize=12)
ax.set_xlabel("主方向序号", fontsize=11)
ax.set_ylabel("$\\cos\\theta$", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
fig_path = os.path.join(OUT, "fig_04_17_svd_autoencoder.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print("[图片] 已保存:", fig_path)
