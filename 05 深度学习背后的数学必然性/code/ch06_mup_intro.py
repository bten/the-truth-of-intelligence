"""
初探 MuP：前向/反向/损失增量的尺度不变性与学习率迁移
参考：苏剑林《初探MuP：超参数的跨模型尺度迁移规律》
      https://spaces.ac.cn/archives/10770

模型簇：Y_in = X W_in,  Y_out = MLP(Y_in),  Z = Y_out W_out，
其中 W_in: d_in×d, W_k: d×d, W_out: d×d_out。
本脚本测量三类参数梯度的 RMS 随宽度 d 的指数，并核验按 MuP 缩放后 ΔL 稳定。
运行：python ch06_mup_intro.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
DIN, DOUT, K, BATCH = 32, 8, 3, 16
WIDTHS = [32, 64, 128, 256, 512]


def make_weights(d):
    Win = rng.standard_normal((DIN, d)) / np.sqrt(DIN)
    Ws = [rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(K)]
    Wout = rng.standard_normal((d, DOUT)) / d
    return Win, Ws, Wout


def gradients(d):
    Win, Ws, Wout = make_weights(d)
    X = rng.standard_normal((BATCH, DIN))
    H = [X @ Win]
    for W in Ws:
        H.append(H[-1] @ W)
    GZ = rng.standard_normal((BATCH, DOUT))
    Gout = H[-1].T @ GZ
    GH = GZ @ Wout.T
    GWs = []
    for k in range(K - 1, -1, -1):
        GWs.append(H[k].T @ GH)
        GH = GH @ Ws[k].T
    Gin = X.T @ GH
    return Gin, GWs[::-1], Gout


def rms(A):
    return float(np.sqrt(np.mean(A**2)))


rows = []
for d in WIDTHS:
    Gin, GWs, Gout = [], [], []
    for _ in range(4):
        g_in, g_ws, g_out = gradients(d)
        Gin.append(rms(g_in))
        GWs.append(np.mean([rms(g) for g in g_ws]))
        Gout.append(rms(g_out))
    rows.append((d, np.mean(Gin), np.mean(GWs), np.mean(Gout)))

d = np.array([r[0] for r in rows], float)
gin, gmid, gout = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
slope = lambda y: np.polyfit(np.log(d), np.log(y), 1)[0]
print("梯度 RMS 的宽度指数：W_in %.3f, W_mid %.3f, W_out %.3f"
      % (slope(gin), slope(gmid), slope(gout)))

# 按 MuP 缩放学习率后，单步损失增量 |ΔL| 应保持 Θ(1)
# SGD: |ΔL| ≈ Σ η_block ||G||_F²，η_in=d, η_mid=1, η_out=1/d
sgd = DIN * d**2 * gin**2 + d**2 * gmid**2 + DOUT * gout**2
# Adam: |ΔL| ≈ Σ η_block |G|_1，η_in=1, η_mid=1/d, η_out=1/d
adam = DIN * d * gin + d * gmid + DOUT * gout
# Muon: |ΔL| ≈ Σ η_block ||G||_F，η_in=√d, η_mid=1, η_out=1/√d
muon = np.sqrt(DIN) * d * gin + d * gmid + np.sqrt(DOUT) * gout

print("SGD  ΔL（已缩放）跨度: %.3f ~ %.3f" % (sgd.min(), sgd.max()))
print("Adam ΔL（L1 近似）跨度: %.3f ~ %.3f" % (adam.min(), adam.max()))
print("Muon ΔL（F 范数近似）跨度: %.3f ~ %.3f" % (muon.min(), muon.max()))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.loglog(d, gin, "o-", label="W_in (slope %.2f)" % slope(gin))
ax.loglog(d, gmid, "s-", label="W_mid (slope %.2f)" % slope(gmid))
ax.loglog(d, gout, "^-", label="W_out (slope %.2f)" % slope(gout))
ax.set_xlabel("width d")
ax.set_ylabel("gradient RMS")
ax.set_title("Gradient scales: 1/d, 1/d, Theta(1)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.semilogx(d, sgd / sgd[0], "o-", label="SGD")
ax.semilogx(d, adam / adam[0], "s-", label="Adam (L1)")
ax.semilogx(d, muon / muon[0], "^-", label="Muon (F)")
ax.axhline(1, color="gray", ls="--")
ax.set_xlabel("width d")
ax.set_ylabel("Delta L / Delta L(d=32)")
ax.set_title("MuP learning-rate scaling keeps Delta L stable")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("fig_05_06_mup_intro.png", dpi=150)
print("图已保存：fig_05_06_mup_intro.png")
