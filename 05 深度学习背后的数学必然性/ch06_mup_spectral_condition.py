"""
高阶 MuP：谱条件缩放 ||W||_2 = Θ(sqrt(d_k/d_{k-1})) 的数值核验
参考：苏剑林《高阶MuP：更简明但更高明的谱条件缩放》
      https://spaces.ac.cn/archives/10795

谱条件：||W_k||_2 = Θ(sqrt(d_k/d_{k-1}))，
        ||ΔW_k||_2 = Θ(sqrt(d_k/d_{k-1}))。
初始化标准差：σ_k = Θ(sqrt((1/d_{k-1}) min(1, d_k/d_{k-1}))).
运行：python ch06_mup_spectral_condition.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(19)
DIN, DOUT, K, BATCH = 64, 8, 3, 16
WIDTHS = [64, 128, 256, 512, 1024]


def spec(A):
    return float(np.linalg.svd(A, compute_uv=False)[0])


def sigma(d_prev, d_next):
    return np.sqrt((1 / d_prev) * min(1.0, d_next / d_prev))


# ---------- 1) 初始化：谱范数 / sqrt(d_k/d_{k-1}) 应为 Θ(1) ----------
ratios = []
for d_prev, d_next in [(64, 64), (64, 1024), (1024, 8), (256, 256), (128, 512)]:
    vals = []
    for _ in range(20):
        W = rng.standard_normal((d_prev, d_next)) * sigma(d_prev, d_next)
        vals.append(spec(W) / np.sqrt(d_next / d_prev))
    ratios.append(np.mean(vals))
print("初始化谱范数比 ||W||_2/sqrt(d_k/d_{k-1})：%.3f ~ %.3f（均值为常数）"
      % (min(ratios), max(ratios)))

# ---------- 2) 梯度与增量：谱范数的宽度指数 ----------
def grads(d):
    Win = rng.standard_normal((DIN, d)) * sigma(DIN, d)
    Ws = [rng.standard_normal((d, d)) * sigma(d, d) for _ in range(K)]
    Wout = rng.standard_normal((d, DOUT)) * sigma(d, DOUT)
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
    return Gin, GWs, Gout


g_in, g_mid, g_out, delta_ratio = [], [], [], []
for d in WIDTHS:
    vals = [grads(d) for _ in range(5)]
    Gin = np.mean([spec(v[0]) for v in vals])
    Gmid = np.mean([np.mean([spec(g) for g in v[1]]) for v in vals])
    Gout = np.mean([spec(v[2]) for v in vals])
    g_in.append(Gin), g_mid.append(Gmid), g_out.append(Gout)
    # 取 η_in=d/d_in, η_mid=1, η_out=d_out/d，检查 ||ΔW||_2/sqrt(d_k/d_{k-1})
    r_in = (d / DIN) * Gin / np.sqrt(d / DIN)
    r_mid = 1.0 * Gmid / 1.0
    r_out = (DOUT / d) * Gout / np.sqrt(DOUT / d)
    delta_ratio.append((r_in, r_mid, r_out))

d = np.array(WIDTHS, float)
slope = lambda y: np.polyfit(np.log(d), np.log(y), 1)[0]
print("梯度谱范数指数：W_in %.2f, W_mid %.2f, W_out %.2f"
      % (slope(g_in), slope(g_mid), slope(g_out)))
delta_ratio = np.array(delta_ratio)
print("按谱条件取 η 后，||ΔW||_2/sqrt(d_k/d_{k-1})："
      "in %.2f~%.2f, mid %.2f~%.2f, out %.2f~%.2f"
      % (delta_ratio[:, 0].min(), delta_ratio[:, 0].max(),
         delta_ratio[:, 1].min(), delta_ratio[:, 1].max(),
         delta_ratio[:, 2].min(), delta_ratio[:, 2].max()))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
labels = ["64->64", "64->1024", "1024->8", "256->256", "128->512"]
ax.bar(labels, ratios, color="#4C72B0")
ax.axhline(1, color="gray", ls="--")
ax.set_ylabel("||W||_2 / sqrt(d_k/d_{k-1})")
ax.set_title("Initialization under the spectral condition")
ax.tick_params(axis="x", rotation=20)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ax.loglog(d, g_in, "o-", label="W_in (slope %.2f)" % slope(g_in))
ax.loglog(d, g_mid, "s-", label="W_mid (slope %.2f)" % slope(g_mid))
ax.loglog(d, g_out, "^-", label="W_out (slope %.2f)" % slope(g_out))
ax.set_xlabel("width d")
ax.set_ylabel("gradient spectral norm")
ax.set_title("Gradient spectra: d^{-1/2}, 1, d^{1/2}")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("fig_05_06_mup_spectral_condition.png", dpi=150)
print("图已保存：fig_05_06_mup_spectral_condition.png")
