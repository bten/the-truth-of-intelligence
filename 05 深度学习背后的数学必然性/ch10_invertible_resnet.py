# -*- coding: utf-8 -*-
"""
可逆 ResNet：压缩映射、不动点求逆与对数行列式
y = x + g(x), Lip(g) <= c < 1 保证可逆；
逆函数由 x_{n+1}=y-g(x_n) 给出，log|det(I+J_g)| 用迹展开与 Hutchinson 估计。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
rng = np.random.RandomState(7)

n = 8
W1 = rng.randn(n, n); W1 /= np.linalg.norm(W1, 2)
W2 = rng.randn(n, n); W2 /= np.linalg.norm(W2, 2)
b1 = 0.1 * rng.randn(n)


def g(x, c):
    return c * (W2 @ np.tanh(W1 @ x + b1))


def forward(x, c):
    return x + g(x, c)


def inverse_fixed(y, c, n_iter=5000):
    x = y.copy()
    hist = [x.copy()]
    for _ in range(n_iter):
        x = y - g(x, c)
        hist.append(x.copy())
    return x, np.array(hist)


def jac_g(x, c):
    u = W1 @ x + b1
    return c * W2 @ np.diag(1.0 - np.tanh(u) ** 2) @ W1


# 经验 Lipschitz 比
def empirical_lip(c, m=300):
    best = 0.0
    for _ in range(m):
        x = rng.randn(n); y = rng.randn(n)
        s = rng.uniform(0.2, 1.0)
        y = x + s * (y - x) / np.linalg.norm(y - x)
        best = max(best, np.linalg.norm(g(x, c) - g(y, c)) / np.linalg.norm(x - y))
    return best


results = {}
for c in (0.5, 0.7, 0.9):
    x_true = rng.randn(n)
    y = forward(x_true, c)
    x_rec, hist = inverse_fixed(y, c)
    err = np.linalg.norm(hist - x_true, axis=1)
    # 达到 1e-10 的步数
    idx = np.where(err < 1e-10)[0]
    n_iter = idx[0] if len(idx) else -1
    # 误差界 c^n/(1-c)||x1-x0||
    x0, x1 = hist[0], hist[1]
    d0 = np.linalg.norm(x1 - x0)
    bound = c ** n_iter / (1 - c) * d0 if n_iter >= 0 else np.nan
    steps = np.linalg.norm(np.diff(hist, axis=0), axis=1)
    rate = np.median(steps[5:15] / np.maximum(steps[4:14], 1e-300))
    results[c] = dict(err=err, n_iter=n_iter, bound=bound, d0=d0, rate=rate,
                      lip=empirical_lip(c), x_true=x_true, y=y)

# 雅可比与 logdet
x_probe = rng.randn(n)
Jg = jac_g(x_probe, 0.7)
J = np.eye(n) + Jg
sign, logdet_exact = np.linalg.slogdet(J)

series = []
P = np.eye(n)
for k in range(1, 65):
    P = P @ Jg
    series.append(((-1) ** (k - 1)) * np.trace(P) / k)
series = np.array(series)
partial = np.cumsum(series)


def hutchinson_logdet(c, N, m, seed=1):
    rg = np.random.RandomState(seed)
    x = x_probe
    Jg = jac_g(x, c)
    U = rg.randn(m, n)
    V = U.copy()
    s = np.zeros(m)
    for k in range(1, N + 1):
        V = V @ Jg.T
        s += ((-1) ** (k - 1)) * np.sum(U * V, axis=1) / k
    return s.mean()


hut = {}
for N, m in [(4, 64), (8, 64), (16, 64)]:
    hut[(N, m)] = hutchinson_logdet(0.7, N, m)

# Hutchinson 的偏差与标准差（200 次独立试验）
bias_std = {}
for m in (1, 16, 64, 256):
    vals = np.array([hutchinson_logdet(0.7, 16, m, seed=100 + t) for t in range(200)])
    bias_std[m] = (np.mean(vals) - logdet_exact, np.std(vals))

# 体积：logdet 的分布
vol = {}
for c in (0.5, 0.7, 0.9):
    vals = []
    trs = []
    for _ in range(300):
        x = rng.randn(n)
        Jg = jac_g(x, c)
        _, ld = np.linalg.slogdet(np.eye(n) + Jg)
        vals.append(ld)
        trs.append(np.trace(Jg))
    vol[c] = dict(vals=np.array(vals), trs=np.array(trs))

print("=== 经验 Lipschitz 比 ===")
for c in (0.5, 0.7, 0.9):
    print("c=%.1f  empirical Lip(g)=%.6f" % (c, results[c]["lip"]))
print()
print("=== 不动点求逆 ===")
for c in (0.5, 0.7, 0.9):
    r = results[c]
    print("c=%.1f  steps to 1e-10: %d  err=%.3e  bound=%.3e  ||x1-x0||=%.6f  empirical rate=%.6f" %
          (c, r["n_iter"], r["err"][-1], r["bound"], r["d0"], r["rate"]))
print()
print("=== logdet 级数 (c=0.7) ===")
print("exact logdet = %.10f" % logdet_exact)
for N in (2, 4, 8, 16, 32):
    print("N=%2d  partial=%.10f  error=%.3e" % (N, partial[N - 1], abs(partial[N - 1] - logdet_exact)))
print()
print("=== Hutchinson 迹估计 (c=0.7, N=16) ===")
for key, val in hut.items():
    print("N=%2d m=%3d  est=%.6f  error=%.3e" % (key[0], key[1], val, abs(val - logdet_exact)))
print("200 次独立试验: m=1 bias=%.3e std=%.6f" % bias_std[1])
for m in (16, 64, 256):
    print("200 次独立试验: m=%3d bias=%.3e std=%.6f" % (m, bias_std[m][0], bias_std[m][1]))
print()
print("=== 体积变化 (300 个随机点) ===")
for c in (0.5, 0.7, 0.9):
    v = vol[c]
    print("c=%.1f  max|logdet|=%.6f  mean=%.3e  std=%.6f  corr(logdet,trJg)=%.6f  max forward Jacobian norm=%.4f" %
          (c, np.max(np.abs(v["vals"])), np.mean(v["vals"]), np.std(v["vals"]),
           np.corrcoef(v["vals"], v["trs"])[0, 1],
           max(np.linalg.norm(jac_g(rng.randn(n), c) + np.eye(n), 2) for _ in range(50))))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
for c in (0.5, 0.7, 0.9):
    ax.semilogy(np.arange(len(results[c]["err"])), results[c]["err"] + 1e-300, label="c=%.1f" % c)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
ax.set_xlabel("fixed-point iterations"); ax.set_ylabel(r"$\|x_n-x^*\|$")
ax.set_title("压缩映射的线性收敛"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(np.arange(1, 33), np.abs(partial[:32] - logdet_exact), "o-")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
ax.set_xlabel("truncation N")
ax.set_ylabel("|partial - exact|"); ax.set_title(r"$\log\det$ 的迹级数截断误差")
ax.grid(alpha=0.3)

ax = axes[2]
for c, col in [(0.5, "C0"), (0.7, "C1"), (0.9, "C2")]:
    ax.hist(vol[c]["vals"], bins=40, alpha=0.55, label="c=%.1f" % c, color=col)
ax.set_xlabel(r"$\log|\det(I+J_g)|$"); ax.set_ylabel("频数")
ax.set_title("可逆 ResNet 的局部体积变化"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_invertible_resnet.png", dpi=150)
print("saved fig_05_10_invertible_resnet.png")
