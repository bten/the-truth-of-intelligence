"""
Muon 续集：谱范数约束、权重衰减上界与 Update RMS 对齐
参考：苏剑林《Muon续集：为什么我们选择尝试Muon？》
      https://spaces.ac.cn/archives/10739

要点：
  argmin Tr(G^T ΔW) s.t. ||ΔW||_2 ≤ η  ⇒  ΔW = -η msign(G)
  ||W_t|| ≤ max(||W_{t-1}||, ||Φ_t/λ||)  ⇒  ||W_t|| ≤ max(||W_0||, 1/λ)
  RMS[msign(M)] = sqrt(r/(nm)) → 1/sqrt(max(n,m))（满秩）
运行：python ch06_muon_scalable.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(23)


def msign(X):
    U, _, Vh = np.linalg.svd(X, full_matrices=False)
    return U @ Vh


def rms(A):
    return float(np.sqrt(np.mean(A**2)))


def entropy(A):
    s = np.linalg.svd(A, compute_uv=False)
    p = s**2 / np.sum(s**2)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(len(s)))


# ---------- 1) Update RMS 的解析公式 ----------
for shape in [(64, 64), (64, 128), (128, 64)]:
    M = rng.standard_normal(shape)
    r = min(shape)
    emp = rms(msign(M))
    theory = np.sqrt(r / (shape[0] * shape[1]))
    print("shape %s: RMS(msign)=%.5f, sqrt(r/nm)=%.5f" % (shape, emp, theory))
print("方阵 d=1024 时理论值 1/sqrt(d) = %.5f" % (1 / np.sqrt(1024)))

# ---------- 2) 权重衰减的谱范数上界 ----------
n, eta, lam, steps = 64, 0.5, 0.1, 400
W = rng.standard_normal((n, n))
W = W / np.linalg.svd(W, compute_uv=False)[0] * 3.0
bound = max(np.linalg.svd(W, compute_uv=False)[0], 1 / lam)
norms = []
for _ in range(steps):
    Phi = msign(rng.standard_normal((n, n)))
    W = W - eta * (Phi + lam * W)
    norms.append(np.linalg.svd(W, compute_uv=False)[0])
norms = np.array(norms)
print("WD 上界 %.3f，轨迹最大谱范数 %.3f（比值 %.3f）"
      % (bound, norms.max(), norms.max() / bound))
print("msign 的谱范数偏差 max| ||msign||_2 - 1 | = %.2e"
      % max(abs(np.linalg.svd(msign(rng.standard_normal((n, n))), compute_uv=False)[0] - 1)
            for _ in range(20)))

# ---------- 3) 最小作用量：谱范数约束下的最优下降方向 ----------
G = rng.standard_normal((n, n))
nuc = np.sum(np.linalg.svd(G, compute_uv=False))
Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
gain_msign = np.sum(G * msign(G)) / nuc
gain_sgd = np.sum(G * G) / np.linalg.svd(G, compute_uv=False)[0] / nuc
gain_rand = np.sum(G * Q) / nuc
print("谱范数约束下的下降量/核范数：msign %.6f，SGD 方向 %.4f，随机正交 %.4f"
      % (gain_msign, gain_sgd, gain_rand))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.plot(norms, label="spectral norm of W_t")
ax.axhline(bound, color="C3", ls="--", label="max(||W_0||, 1/lambda)")
ax.set_xlabel("step")
ax.set_ylabel("spectral norm")
ax.set_title("Weight decay keeps the spectral norm bounded")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.bar(["msign", "SGD dir.", "random Q"], [gain_msign, gain_sgd, gain_rand],
       color=["#4C72B0", "#C44E52", "#55A868"])
ax.axhline(1.0, color="gray", ls="--")
ax.set_ylabel("Tr(G^T dW) / ||G||_*")
ax.set_title("msign attains the von Neumann upper bound")
ax.set_ylim(0, 1.1)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("fig_05_06_muon_scalable.png", dpi=150)
print("图已保存：fig_05_06_muon_scalable.png")
