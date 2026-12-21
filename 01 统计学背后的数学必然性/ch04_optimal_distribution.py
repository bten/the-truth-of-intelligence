"""第 4.7 节：概率空间的最小化与最优分布

数值核验四件事：
1. 最大熵 + 均值约束的闭式解（截断几何分布）与拉格朗日乘子；
2. 对偶函数 g(lambda) 的凹性与 -H* 的等价（凸共轭）；
3. 非均匀先验下的最小 KL 投影 = 指数族倾斜；
4. 单纯形上的最优性条件 p·∇F = min ∇F（Sparsemax）。
"""
import math

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
np.random.seed(42)


def softmax(a):
    a = np.asarray(a, dtype=float)
    e = np.exp(a - a.max())
    return e / e.sum()


def logsumexp(a):
    a = np.asarray(a, dtype=float)
    m = a.max()
    return m + np.log(np.exp(a - m).sum())


def entropy(p):
    p = np.asarray(p, dtype=float)
    nz = p > 0
    return -float(p[nz] @ np.log(p[nz]))


def kl_div(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    nz = p > 0
    return float(p[nz] @ np.log(p[nz] / q[nz]))


def solve_lambda(mean_fn, target, lo=-20.0, hi=20.0):
    """mean_fn 关于 lambda 单调递减，二分反解。"""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mean_fn(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------- 1. 最大熵 + 均值约束：截断几何分布 ----------------
n = 10
x = np.arange(n, dtype=float)
mu = 3.0


def p_expo(lam):
    return softmax(-lam * x)


lam_star = solve_lambda(lambda l: float(x @ p_expo(l)), mu)
p_star = p_expo(lam_star)
logZ = logsumexp(-lam_star * x)
kkt = np.log(p_star) + lam_star * x + logZ
H_star = entropy(p_star)

p_uni = np.zeros(n)
p_uni[:7] = 1.0 / 7.0
H_uni = entropy(p_uni)
H_two = math.log(2.0)

print("【1】最大熵 + 均值约束（x = 0..9, E[x] = 3）")
print(f"    lambda* = {lam_star:.6f},  E_p[x] = {x @ p_star:.10f},  约束误差 = {abs(x @ p_star - mu):.2e}")
print(f"    KKT 平坦性 max|log p_i + lambda x_i + log Z| = {np.abs(kkt).max():.2e}")
print(f"    H(p*) = {H_star:.6f} nats,  H(uniform 0..9) = {math.log(10):.6f},  "
      f"H(uniform 0..6) = {H_uni:.6f},  H(two-point) = {H_two:.6f}")

# 对偶：g(lambda) = -lambda*mu - log Z(lambda)，凸共轭
lams = np.linspace(-1.0, 2.0, 3001)
dual = -lams * mu - np.array([logsumexp(-l * x) for l in lams])
i_best = int(np.argmax(dual))


def entropy_at(m):
    lam = solve_lambda(lambda l: float(x @ p_expo(l)), m)
    p = p_expo(lam)
    return entropy(p), lam


H_plus, _ = entropy_at(mu + 0.05)
H_minus, _ = entropy_at(mu - 0.05)
slope = (H_plus - H_minus) / 0.1

print("【2】对偶视角")
print(f"    对偶最大点 lambda = {lams[i_best]:.4f},  g_max = {dual[i_best]:.10f},  "
      f"-H* = {-H_star:.10f},  偏差 = {abs(dual[i_best] + H_star):.2e}")
print(f"    精确代入 lambda*: g(lambda*) = {-lam_star * mu - logZ:.10f},  "
      f"dH/dmu 数值 = {slope:.6f},  理论 -lambda* = {-lam_star:.6f},  "
      f"二阶差分最大 = {np.diff(dual, 2).max():.2e} (<=0 即凹)")

# ---------------- 3. 最小 KL 投影：非均匀先验 -> 指数族倾斜 ----------------
q = np.array([math.comb(9, i) for i in range(n)], dtype=float)
q /= q.sum()
mu_q = 2.0


def p_tilt(lam):
    return softmax(np.log(q) - lam * x)


lam_q = solve_lambda(lambda l: float(x @ p_tilt(l)), mu_q)
p_q = p_tilt(lam_q)
logZ_q = logsumexp(np.log(q) - lam_q * x)
kkt_q = np.log(p_q) - np.log(q) + lam_q * x + logZ_q
KL_star = kl_div(p_q, q)

p_alt = np.zeros(n)
p_alt[:5] = 0.2  # 0..4 均匀，均值恰为 2，是可行竞争者
KL_alt = kl_div(p_alt, q)

print("【3】最小 KL 投影（先验 q = Binomial(9, 0.5), E[x] = 2）")
print(f"    lambda* = {lam_q:.6f},  E_p[x] = {x @ p_q:.10f},  约束误差 = {abs(x @ p_q - mu_q):.2e}")
print(f"    KKT 平坦性 max|log(p_i/q_i) + lambda x_i + log Z_q| = {np.abs(kkt_q).max():.2e}")
print(f"    KL(p*||q) = {KL_star:.6f},  KL(uniform 0..4||q) = {KL_alt:.6f},  "
      f"KL(q||q) = {float(np.sum(q * np.log(q / q))):.1f}")

# ---------------- 4. 二阶矩约束：离散高斯与微分熵 ----------------
h = 0.05
xg = np.arange(-6.0, 6.0 + 0.5 * h, h)


def p_gauss(b):
    return softmax(b * xg**2)


def var_gauss(b):
    p = p_gauss(b)
    m = float(p @ xg)
    return float(p @ (xg - m) ** 2)


blo, bhi = -8.0, 0.0
for _ in range(400):
    mid = 0.5 * (blo + bhi)
    if var_gauss(mid) > 1.0:
        bhi = mid
    else:
        blo = mid
b_star = 0.5 * (blo + bhi)
pg = p_gauss(b_star)
logZg = logsumexp(b_star * xg**2)
kkt_g = np.log(pg) - b_star * xg**2 + logZg
Hg = entropy(pg)
H_diff = Hg + math.log(h)
H_theory = 0.5 * math.log(2 * math.pi * math.e)
pdf_err = np.abs(pg / h - np.exp(-xg**2 / 2) / math.sqrt(2 * math.pi)).max()

print("【4】二阶矩约束的最小熵分布（网格步长 h = 0.05）")
print(f"    b* = {b_star:.6f},  E[x] = {pg @ xg:.2e},  Var = {pg @ (xg - pg @ xg) ** 2:.10f}")
print(f"    KKT 平坦性 max|log p_i - b x_i^2 + log Z| = {np.abs(kkt_g).max():.2e}")
print(f"    H + log(1/h) = {H_diff:.8f},  理论 0.5 log(2*pi*e) = {H_theory:.8f}")
print(f"    与 N(0,1) 密度最大偏差 = {pdf_err:.2e}")

# ---------------- 5. 单纯形最优性条件与 Sparsemax ----------------
z = np.random.normal(0.0, 1.0, 20)


def project_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    idx = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / idx > 0)[0][-1]
    theta = css[rho] / (rho + 1.0)
    return np.maximum(v - theta, 0.0), theta


p = np.ones(len(z)) / len(z)
eta = 0.2
for _ in range(5000):
    p, _ = project_simplex(p - eta * 2.0 * (p - z))

p_sparse, theta = project_simplex(z)
grad = 2.0 * (p - z)
stat_gap = abs(float(p @ grad) - float(grad.min()))

print("【5】单纯形投影梯度下降（F(p) = ||p - z||^2, n = 20）")
print(f"    与 Sparsemax 闭式解 max|p_PGD - p*| = {np.abs(p - p_sparse).max():.2e}")
print(f"    最优性条件 |p·grad F - min grad F| = {stat_gap:.2e},  支撑集大小 = {int((p > 1e-8).sum())},  theta = {theta:.6f}")

# ---------------- 绘图 ----------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ax = axes[0, 0]
ax.bar(x - 0.2, p_star, width=0.4, color="steelblue", label=f"最大熵解 $p^*$ (H={H_star:.4f})")
ax.bar(x + 0.2, p_uni, width=0.4, color="lightgray", label=f"可行均匀分布 (H={H_uni:.4f})")
ax.set_title("均值约束下的最大熵：截断几何分布", fontsize=12)
ax.set_xlabel("x")
ax.set_ylabel("概率 $p_i$")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(lams, dual, color="crimson", lw=2, label=r"对偶 $g(\lambda)=-\lambda\mu-\log Z(\lambda)$")
ax.axvline(lam_star, color="k", ls="--", lw=1.2, label=rf"$\lambda^*={lam_star:.4f}$")
ax.axhline(-H_star, color="steelblue", ls=":", lw=1.5, label=rf"$-H^*={-H_star:.4f}$")
ax.plot(lams[i_best], dual[i_best], "ko", ms=5)
ax.set_title("凸共轭对偶：凹函数在 $\\lambda^*$ 取最大", fontsize=12)
ax.set_xlabel(r"$\lambda$")
ax.set_ylabel("对偶值")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
ax.plot(x, q, "o-", color="gray", lw=2, label="先验 $q$ (Binomial(9,0.5))")
ax.plot(x, p_q, "s-", color="darkgreen", lw=2, label=f"KL 投影 $p^*$ (KL={KL_star:.4f})")
ax.plot(x, p_alt, "^--", color="orange", lw=1.5, label=f"可行均匀解 (KL={KL_alt:.4f})")
ax.set_title("最小 KL 投影 = 指数族倾斜 $p_i \\propto q_i e^{-\\lambda x_i}$", fontsize=12)
ax.set_xlabel("x")
ax.set_ylabel("概率")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(xg, pg / h, color="purple", lw=2, label="离散最大熵解 / h")
ax.plot(xg, np.exp(-xg**2 / 2) / math.sqrt(2 * math.pi), "k--", lw=1.5, label="N(0,1) 密度")
ax.set_title(f"二阶矩约束：离散高斯（差分熵={H_diff:.4f}，理论={H_theory:.4f}）", fontsize=12)
ax.set_xlabel("x")
ax.set_ylabel("密度")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("fig_01_04_optimal_distribution.png", dpi=150, bbox_inches="tight")
print("图片已保存: fig_01_04_optimal_distribution.png")
