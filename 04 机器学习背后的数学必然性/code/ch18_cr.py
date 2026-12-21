"""CR 近似：按 ||x_i|| ||y_i|| 选列、精确枚举与采样误差。

参考：https://spaces.ac.cn/archives/10427
"""
import itertools

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(2)

n, m, l, r = 60, 50, 16, 4
X = np.random.randn(n, l)
Y = np.random.randn(l, m)
M = X @ Y

xn = np.linalg.norm(X, axis=0)
yn = np.linalg.norm(Y, axis=1)
w = xn * yn
Mnorm = np.linalg.norm(M)


def cr_err(S):
    return np.linalg.norm(X[:, S] @ Y[S, :] - M) / Mnorm


# 1. 按模长乘积选列 vs 精确枚举 vs 随机
def brute(rr):
    best, bestS = np.inf, None
    for S in itertools.combinations(range(l), rr):
        e = cr_err(list(S))
        if e < best:
            best, bestS = e, S
    return best, bestS


print(" r   norm-top   brute-force   random-mean   norm/brute")
table = []
for rr in range(1, r + 1):
    S = list(np.argsort(w)[-rr:])
    e_top = cr_err(S)
    e_bf, S_bf = brute(rr)
    e_rnd = np.mean([cr_err(list(np.random.choice(l, rr, replace=False))) for _ in range(2000)])
    table.append((rr, e_top, e_bf, e_rnd))
    print("%2d   %.6f    %.6f      %.6f      %.6f" % (rr, e_top, e_bf, e_rnd, e_top / e_bf))

# 2. 采样估计的期望误差：p_i ∝ ||v_i||
p = w / w.sum()
T = 4000
mse = 0.0
for _ in range(T):
    idx = np.random.choice(l, r, replace=True, p=p)
    acc = np.zeros((n, m))
    for i in idx:
        acc += (1.0 / (r * p[i])) * np.outer(X[:, i], Y[i, :])
    mse += np.linalg.norm(acc - M) ** 2
mse /= T
theory = ((w.sum() ** 2 - Mnorm ** 2) / r)
print("sampling r=%d: empirical MSE=%.6f  theory=%.6f  rel diff=%.4f" % (
    r, mse, theory, abs(mse - theory) / theory))
print("sqrt(MSE)/||M||_F = %.6f" % (np.sqrt(mse) / Mnorm))

# 3. 复杂度对比
print("flops XY: l*n*m =", l * n * m, " flops CR: r*n*m =", r * n * m,
      " ratio = %.1f" % (l / r))
print("brute C(%d,%d) =" % (l, r), len(list(itertools.combinations(range(l), r))))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].semilogy(np.arange(1, l + 1), np.sort(w)[::-1], "o-")
axes[0].set_title("column scores ||x_i|| ||y_i||")
axes[0].set_xlabel("rank of score")
axes[0].grid(alpha=0.3)

rs = [row[0] for row in table]
axes[1].plot(rs, [row[1] for row in table], "b-o", label="top-||x_i|| ||y_i||")
axes[1].plot(rs, [row[2] for row in table], "k-o", label="brute force (optimal)")
axes[1].plot(rs, [row[3] for row in table], "r--o", label="random subset")
axes[1].set_xlabel("r")
axes[1].set_ylabel("relative F error")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_04_18_cr.png", dpi=150)
print("saved fig_04_18_cr.png")
