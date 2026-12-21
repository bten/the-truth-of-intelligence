"""
为什么梯度裁剪的默认模长是 1：稳定训练给出的尺度
参考：苏剑林《为什么梯度裁剪的默认模长是1？》
      https://spaces.ac.cn/archives/10657

SGD:  ΔL ≈ -η||g||^2，稳定训练要求 |ΔL| < η ⇒ ||g|| < 1。
Adam（SignSGD 近似）: ΔL ≈ -η||g||_1 = -η sqrt(N)||g|| cos(sign(g), g)，
故保持 ΔL 不变需 η ∝ 1/sqrt(N)。
运行：python ch06_grad_clip_unit.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(31)

# ---------- 1) L1 分解恒等式与 cos(sign(g), g) ----------
for N in [10**3, 10**4, 10**5]:
    g = rng.standard_normal(N) * 0.01
    cosv = np.sum(np.abs(g)) / (np.sqrt(N) * np.linalg.norm(g))
    lhs = np.linalg.norm(g, 1)
    rhs = np.sqrt(N) * np.linalg.norm(g) * cosv
    print("N=%6d: ||g||_1=%.4f, 恒等式误差 %.2e, cos=%.4f"
          % (N, lhs, abs(lhs - rhs) / lhs, cosv))

# ---------- 2) SGD 轨迹：稳定训练下 ||g|| 长期小于 1 ----------
def run_sgd(scale, lr=0.5, steps=600):
    H = np.diag(np.linspace(0.1, 2.0, 64))
    theta_star = rng.standard_normal(64)
    theta = theta_star + scale * rng.standard_normal(64)
    gn, dl, frac_clip = [], [], 0
    for _ in range(steps):
        g = H @ (theta - theta_star)
        gn.append(np.linalg.norm(g))
        dl.append(-lr * np.dot(g, g))
        frac_clip += int(np.linalg.norm(g) > 1)
        theta = theta - lr * g
    return np.array(gn), np.array(dl), frac_clip / steps


gn_good, dl_good, frac_good = run_sgd(0.05)
gn_bad, dl_bad, frac_bad = run_sgd(1.0)
print("标准初始化：初始 ||g||=%.3f，全程最大 %.3f，超过 1 的比例 %.1f%%"
      % (gn_good[0], gn_good.max(), 100 * frac_good))
print("激进初始化：初始 ||g||=%.3f，全程最大 %.3f，超过 1 的比例 %.1f%%"
      % (gn_bad[0], gn_bad.max(), 100 * frac_bad))
print("标准初始化：|ΔL| 最大 %.4f（学习率 η=0.5，恒小于 η）" % np.abs(dl_good).max())

# ---------- 3) Adam 学习率与 sqrt(N) 成反比 ----------
Ns = np.array([10**3, 3 * 10**3, 10**4, 3 * 10**4, 10**5], float)
eta_keep = []
for N in Ns.astype(int):
    g = rng.standard_normal(N) / np.sqrt(N) * 0.5
    delta_target = 1e-3
    eta_keep.append(delta_target / np.linalg.norm(g, 1))
eta_keep = np.array(eta_keep)
slope = np.polyfit(np.log(Ns), np.log(eta_keep), 1)[0]
print("Adam 保持 ΔL 恒定的学习率指数 dlog(eta)/dlog(N) = %.3f（理论 -0.5）" % slope)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.semilogy(gn_good, label="small init")
ax.semilogy(gn_bad, alpha=0.7, label="large init")
ax.axhline(1.0, color="C3", ls="--", label="clip threshold tau=1")
ax.set_xlabel("step")
ax.set_ylabel("global gradient norm")
ax.set_title("Stable training keeps ||g|| near or below 1")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.loglog(Ns, eta_keep, "o-", label="eta keeping Delta L fixed")
ax.loglog(Ns, eta_keep[0] * (Ns / Ns[0]) ** (-0.5), "--", label="slope -1/2")
ax.set_xlabel("parameter count N")
ax.set_ylabel("learning rate eta")
ax.set_title("Adam: eta proportional to 1/sqrt(N)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("fig_05_06_grad_clip_unit.png", dpi=150)
print("图已保存：fig_05_06_grad_clip_unit.png")
