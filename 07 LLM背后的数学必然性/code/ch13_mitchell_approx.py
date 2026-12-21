"""Mitchell 近似：用二进制对数把乘法变成加法，相对误差不超过 1/9。

对 p = 2^n (1+x), x in [0,1)，Mitchell 取 log2 p ~= n+x、2^(n+x) ~= 2^n(1+x)。
于是 p*q ~= exp2(log2 p + log2 q)。误差只取决于 x1,x2：
    x1+x2<1  : 比值 (1+x1+x2)/((1+x1)(1+x2))
    x1+x2>=1 : 比值 2(x1+x2)/((1+x1)(1+x2))
两式的最小值都在 x1=x2=1/2 处等于 8/9。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 解析近似 ----------
def mitchell_log2(p):
    p = np.asarray(p, dtype=np.float64)
    n = np.floor(np.log2(p))
    x = p / (2.0 ** n) - 1.0
    return n + x, n, x


def mitchell_exp2(s):
    n = np.floor(s)
    x = s - n
    return (2.0 ** n) * (1.0 + x)


def mitchell_mul(p, q):
    sp, _, _ = mitchell_log2(p)
    sq, _, _ = mitchell_log2(q)
    return mitchell_exp2(sp + sq)


def mitchell_div(p, q):
    sp, _, _ = mitchell_log2(p)
    sq, _, _ = mitchell_log2(q)
    return mitchell_exp2(sp - sq)


# ---------- 误差曲面 ----------
xs = np.linspace(0.0, 0.999999, 2001)
X, Y = np.meshgrid(xs, xs)
ratio = np.where(X + Y < 1.0,
                 (1.0 + X + Y) / ((1.0 + X) * (1.0 + Y)),
                 2.0 * (X + Y) / ((1.0 + X) * (1.0 + Y)))
err = 1.0 - ratio
imax = np.unravel_index(np.argmax(err), err.shape)
print(f"网格 [1,2)x[1,2): 最大相对误差={err.max():.9f}，"
      f"位置 x1={X[imax]:.4f}, x2={Y[imax]:.4f}")
print(f"1/9 = {1/9:.9f}")

# ---------- 随机浮点 ----------
rng = np.random.default_rng(0)
p = 10.0 ** rng.uniform(-3, 3, 1_000_000)
q = 10.0 ** rng.uniform(-3, 3, 1_000_000)
approx = mitchell_mul(p, q)
rel = np.abs(approx - p * q) / (p * q)
print(f"随机 1e6 组 p,q in [1e-3,1e3]: 最大相对误差={rel.max():.9f}, "
      f"平均绝对相对误差={np.mean(np.abs(rel)):.9f}")

# ---------- 除法 ----------
dapprox = mitchell_div(p, q)
drel = np.abs(dapprox - p / q) / (p / q)
print(f"除法最大相对误差={drel.max():.9f}（1/8={1/8:.9f}）")

# ---------- IEEE754 整数位技巧 ----------
a = np.float32(10.0 ** rng.uniform(-2, 2, 1_000_000)).astype(np.float32)
b = np.float32(10.0 ** rng.uniform(-2, 2, 1_000_000)).astype(np.float32)
c = (a.view(np.int32).astype(np.int64) + b.view(np.int32).astype(np.int64)
     - 0x3F800000).astype(np.int32).view(np.float32)
bit_rel = np.abs(c.astype(np.float64) - a.astype(np.float64) * b.astype(np.float64)) \
    / (a.astype(np.float64) * b.astype(np.float64))
print(f"IEEE754 位技巧: 最大相对误差={bit_rel.max():.9f}")
print(f"位技巧与解析 Mitchell 乘法的最大相对偏差="
      f"{np.abs(c.astype(np.float64) - mitchell_mul(a.astype(np.float64), b.astype(np.float64))).max() / (a.astype(np.float64) * b.astype(np.float64)).max():.3e}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
cf = ax.contourf(X, Y, err, levels=30, cmap="viridis")
ax.contour(X, Y, err, levels=[1/9 - 1e-6], colors="red", linewidths=1.2)
ax.plot([0.5], [0.5], "r*", ms=10)
ax.set_xlabel(r"$x_1$")
ax.set_ylabel(r"$x_2$")
ax.set_title("relative error of Mitchell multiplication")
fig.colorbar(cf, ax=ax)

ax = axes[1]
ax.hist(rel, bins=200, log=True, color="tab:blue")
ax.axvline(1/9, color="red", ls="--", label="1/9")
ax.set_xlabel("relative error")
ax.set_ylabel("count (log)")
ax.set_title("random floats: error below 1/9")
ax.legend()
plt.tight_layout()
plt.savefig("fig_07_13_mitchell_approx.png", dpi=150, bbox_inches="tight")
print("saved fig_07_13_mitchell_approx.png")
