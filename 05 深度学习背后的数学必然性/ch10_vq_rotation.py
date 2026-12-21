"""
VQ 的旋转技巧：把 STE 的 dq/dz = I 推广成旋转 + 缩放
参考：苏剑林《VQ的旋转技巧：梯度直通估计的一般推广》
      https://spaces.ac.cn/archives/10489

VQ-VAE 前向：z_q = z + sg[q - z]，反向：dL/dz = dL/dz_q（STE）。
推广：z_q = sg[G] z + sg[q - Gz]，前向仍为 q，反向 dL/dz = G^T dL/dz_q。
旋转技巧取 G = (||q||/||z||) R，R 把单位向量 z/||z|| 旋转到 q/||q||。
运行：python ch10_vq_rotation.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20241101)
d = 8

# ---------- 1) 构造旋转矩阵，核验 R z~ = q~ ----------
z = rng.normal(size=d)
q = rng.normal(size=d)
zn = z / np.linalg.norm(z)
qn = q / np.linalg.norm(q)
u = (qn + zn) / np.linalg.norm(qn + zn)
R = np.eye(d) + 2.0 * np.outer(qn, zn) - 2.0 * np.outer(u, u)

err_map = np.linalg.norm(R @ zn - qn)
err_orth = np.linalg.norm(R.T @ R - np.eye(d))
detR = np.linalg.det(R)
print("R z~ = q~ error %.2e; orthogonality %.2e; det(R)=%.6f" % (err_map, err_orth, detR))

s = np.linalg.norm(q) / np.linalg.norm(z)
G = s * R
print("G z = q error %.2e; scale ||q||/||z||=%.6f" % (np.linalg.norm(G @ z - q), s))

# ---------- 2) G 是相似变换：保角 + 统一缩放 ----------
ang_err, norm_ratio = [], []
for _ in range(500):
    a = rng.normal(size=d)
    b = rng.normal(size=d)
    ca = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    ga, gb = G @ a, G @ b
    cg = np.dot(ga, gb) / (np.linalg.norm(ga) * np.linalg.norm(gb))
    ang_err.append(abs(np.arccos(np.clip(ca, -1, 1)) - np.arccos(np.clip(cg, -1, 1))))
    norm_ratio.append(np.linalg.norm(ga) / np.linalg.norm(a))
ang_err = np.array(ang_err)
norm_ratio = np.array(norm_ratio)
print("conformal: max angle deviation %.2e rad; ||Ga||/||a|| vs s max dev %.2e"
      % (ang_err.max(), np.abs(norm_ratio - s).max()))

# ---------- 3) 梯度回传的不变量 ----------
# gz = G^T gq = s R^T gq。因 R z = q，有 angle(gz, z) = angle(gq, q)，
# 且 ||gz||/||gq|| = s。这比“gz 与 gq 的夹角”更准确地刻画了旋转技巧。
def ang(a, b):
    return np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))


ang_dev, ratio_dev = [], []
for _ in range(500):
    gq = rng.normal(size=d)
    gz = G.T @ gq
    ang_dev.append(abs(ang(gz, z) - ang(gq, q)))
    ratio_dev.append(np.linalg.norm(gz) / np.linalg.norm(gq))
ang_dev = np.array(ang_dev)
ratio_dev = np.array(ratio_dev)
print("gradient invariant: max |angle(gz,z)-angle(gq,q)| = %.2e rad; "
      "||gz||/||gq|| vs s max dev %.2e" % (ang_dev.max(), np.abs(ratio_dev - s).max()))

# 不同尺度下，编码器拿到的重建梯度被放大/缩小了多少
print("scale of encoder gradient for different ||q||/||z||:")
for ratio in [0.1, 0.5, 1.0, 2.0]:
    print("  s=%.1f -> ||gz||/||gq||=%.4f (STE=1)" % (ratio, ratio))

# ---------- 4) 可视化 ----------
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

ax = axes[0, 0]
ax.plot([0, zn[0]], [0, zn[1]], "o-", label=r"$\tilde z$")
ax.plot([0, qn[0]], [0, qn[1]], "o-", label=r"$\tilde q$")
ax.plot([0, (R @ zn)[0]], [0, (R @ zn)[1]], "x--", label=r"$R\tilde z$")
ax.set_aspect("equal")
ax.set_title(r"(a) $R$ maps $\tilde z$ to $\tilde q$")
ax.legend(fontsize=9)

ax = axes[0, 1]
aa = rng.normal(size=(300, d))
bb = rng.normal(size=(300, d))
ca = np.sum(aa * bb, 1) / np.linalg.norm(aa, axis=1) / np.linalg.norm(bb, axis=1)
ga, gb = aa @ G.T, bb @ G.T
cg = np.sum(ga * gb, 1) / np.linalg.norm(ga, axis=1) / np.linalg.norm(gb, axis=1)
ax.scatter(np.degrees(np.arccos(np.clip(ca, -1, 1))),
           np.degrees(np.arccos(np.clip(cg, -1, 1))), s=10, alpha=0.6, label="random pairs")
ax.plot([0, 180], [0, 180], "k--", lw=1, label="y=x")
ax.set_xlabel("angle before G (deg)")
ax.set_ylabel("angle after G (deg)")
ax.set_title("(b) G is conformal")
ax.legend(fontsize=9)

ax = axes[1, 0]
ratios = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0])
ax.plot(ratios, ratios, "o-", label=r"$\|G^\top g_q\|/\|g_q\|=s$")
ax.axhline(1.0, color="k", ls="--", lw=1, label="STE (=1)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$s=\|q\|/\|z\|$")
ax.set_ylabel("encoder gradient scale")
ax.set_title("(c) Scale mismatch against STE")
ax.legend(fontsize=9)

ax = axes[1, 1]
gqs = rng.normal(size=(300, d))
a1 = [ang(G.T @ g, z) for g in gqs]
a2 = [ang(g, q) for g in gqs]
ax.scatter(np.degrees(a2), np.degrees(a1), s=10, alpha=0.6)
ax.plot([0, 180], [0, 180], "k--", lw=1)
ax.set_xlabel(r"$\angle(g_q, q)$ (deg)")
ax.set_ylabel(r"$\angle(g_z, z)$ (deg)")
ax.set_title(r"(d) invariant: $\angle(g_z,z)=\angle(g_q,q)$")

fig.tight_layout()
fig.savefig("fig_05_10_vq_rotation.png", dpi=150)
print("saved fig_05_10_vq_rotation.png")
