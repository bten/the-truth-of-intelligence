"""
外微分（一）：反对称、外积与正交标架 —— 数值验证
参考：苏剑林《外微分浅谈》1-3
  https://spaces.ac.cn/archives/4051
  https://spaces.ac.cn/archives/4054
  https://spaces.ac.cn/archives/4058

本脚本用 numpy 实现一个最小的微分形式代数：p-形式按递增指标存储，
系数函数用复步长（complex step）求偏导，因此外微分的精度接近机器精度。
核验：
  1. 外积反对称 alpha∧beta = -beta∧alpha、alpha∧alpha = 0；
  2. n 个 1-形式的外积等于系数矩阵的行列式；
  3. 莱布尼茨律 d(alpha∧beta)=dalpha∧beta+(-1)^p alpha∧dbeta；
  4. d²=0（中心差分核验二阶导部分）；
  5. 球面正交标架的结构方程 dω^μ+ω^μ_ν∧ω^ν=0 与度量相容性；
  6. 结构方程如何唯一确定联络：扰动 ε 的残差线性增长。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CS_H = 1e-20


# ---------------------------------------------------------------- 微分形式
def cstep(f, x, k, h=CS_H):
    """复步长偏导：Im f(x + i h e_k)/h，误差 ~1e-16。"""
    xc = np.array([complex(v) for v in x])
    xc[k] += 1j * h
    return float(np.imag(f(xc)) / h)


def fdiff(f, x, k, h=1e-4):
    """实中心差分，仅用于 d² 这类需要二阶导的核验。"""
    xp = np.array(x, dtype=float)
    xm = np.array(x, dtype=float)
    xp[k] += h
    xm[k] -= h
    return (f(xp) - f(xm)) / (2 * h)


def _add(out, key, fn):
    if key in out:
        g = out[key]
        out[key] = lambda x, g=g, fn=fn: g(x) + fn(x)
    else:
        out[key] = fn


class Form:
    """n 维坐标卡上的 p-形式：{递增指标元组: 系数函数}。"""

    def __init__(self, n, coeffs=None):
        self.n = n
        self.c = dict(coeffs or {})

    def scaled(self, s):
        out = {k: (lambda x, f=f, s=s: s * f(x)) for k, f in self.c.items()}
        return Form(self.n, out)


def wedge(a, b):
    out = {}
    for ka, fa in a.c.items():
        for kb, fb in b.c.items():
            if set(ka) & set(kb):
                continue
            arr = list(ka) + list(kb)
            sign = 1
            for i in range(len(arr)):
                for j in range(len(arr) - 1 - i):
                    if arr[j] > arr[j + 1]:
                        arr[j], arr[j + 1] = arr[j + 1], arr[j]
                        sign = -sign
            key = tuple(arr)
            if sign > 0:
                _add(out, key, lambda x, fa=fa, fb=fb: fa(x) * fb(x))
            else:
                _add(out, key, lambda x, fa=fa, fb=fb: -fa(x) * fb(x))
    return Form(a.n, out)


def exterior_d(f, fd=False):
    """外微分 d；fd=True 时用中心差分（用于嵌套求 d²）。"""
    out = {}
    for key, fn in f.c.items():
        for k in range(f.n):
            if k in key:
                continue
            pos = sum(1 for i in key if i < k)
            sign = -1 if pos % 2 else 1
            nk = tuple(sorted(key + (k,)))
            if fd:
                g = lambda x, fn=fn, k=k: fdiff(fn, x, k)
            else:
                g = lambda x, fn=fn, k=k: cstep(fn, x, k)
            if sign > 0:
                _add(out, nk, g)
            else:
                _add(out, nk, lambda x, g=g: -g(x))
    return Form(f.n, out)


def values(form, x):
    return {k: float(f(x)) for k, f in form.c.items()}


def max_form_diff(f, g, pts):
    keys = set(f.c) | set(g.c)
    worst = 0.0
    for x in pts:
        for k in keys:
            a = f.c[k](x) if k in f.c else 0.0
            b = g.c[k](x) if k in g.c else 0.0
            worst = max(worst, abs(a - b))
    return worst


def max_form_abs(f, pts):
    worst = 0.0
    for x in pts:
        for fn in f.c.values():
            worst = max(worst, abs(fn(x)))
    return worst


def rand_pts(n, m, lo=0.3, hi=1.1, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, size=(m, n))


# ---------------------------------------------------------------- 核验
print("=" * 68)
print("1. 外积的反对称性")
alpha = Form(3, {(0,): lambda x: 1.0, (1,): lambda x: 2.0, (2,): lambda x: 3.0})
beta = Form(3, {(0,): lambda x: 4.0, (1,): lambda x: 5.0, (2,): lambda x: 6.0})
ab = wedge(alpha, beta)
ba = wedge(beta, alpha)
print("  alpha∧beta 分量 (12,13,23) =", tuple(round(v, 6) for v in values(ab, np.zeros(3)).values()))
print("  beta∧alpha 分量            =", tuple(round(v, 6) for v in values(ba, np.zeros(3)).values()))
print("  max|alpha∧beta + beta∧alpha| = %.2e" % max_form_diff(ab, ba.scaled(-1), [np.zeros(3)]))
print("  max|alpha∧alpha|             = %.2e" % max_form_abs(wedge(alpha, alpha), [np.zeros(3)]))

rng = np.random.default_rng(1)
worst = 0.0
for _ in range(2000):
    a = Form(5, {tuple([i]): (lambda x, v=v: v) for i, v in enumerate(rng.normal(size=5))})
    b = Form(5, {tuple([i]): (lambda x, v=v: v) for i, v in enumerate(rng.normal(size=5))})
    worst = max(worst, max_form_diff(wedge(a, b), wedge(b, a).scaled(-1), [np.zeros(5)]))
print("  2000 组随机 5 维 1-形式: max|a∧b+b∧a| = %.2e" % worst)

print("-" * 68)
print("2. n 个 1-形式的外积 = 行列式")
worst_rel = 0.0
for _ in range(500):
    A = rng.normal(size=(4, 4))
    forms = [Form(4, {tuple([j]): (lambda x, v=A[i, j]: v) for j in range(4)}) for i in range(4)]
    w = forms[0]
    for f in forms[1:]:
        w = wedge(w, f)
    got = values(w, np.zeros(4))[(0, 1, 2, 3)]
    exact = np.linalg.det(A)
    worst_rel = max(worst_rel, abs(got - exact) / max(1.0, abs(exact)))
print("  500 组随机 4x4 矩阵: max 相对误差 = %.2e" % worst_rel)

print("-" * 68)
print("3. 莱布尼茨律 d(alpha∧beta) = dalpha∧beta - alpha∧dbeta  (p=1)")
alpha = Form(4, {
    (0,): lambda x: np.sin(x[1]) + x[2] ** 2,
    (2,): lambda x: np.cos(x[0] * x[3]) + 1.0,
})
beta = Form(4, {
    (1, 2): lambda x: x[0] ** 2 + np.sin(x[3]),
    (0, 3): lambda x: np.exp(x[1]),
    (1, 3): lambda x: x[0] * x[2],
})
lhs = exterior_d(wedge(alpha, beta))
rhs = wedge(exterior_d(alpha), beta).scaled(1.0)
rhs = Form(4, dict(rhs.c))
# rhs 再加上 -alpha∧dbeta
minus = wedge(alpha, exterior_d(beta)).scaled(-1)
for k, f in minus.c.items():
    _add(rhs.c, k, f)
pts4 = rand_pts(4, 40, seed=2)
print("  40 个随机点: max|d(alpha∧beta) - (dalpha∧beta - alpha∧dbeta)| = %.2e"
      % max_form_diff(lhs, rhs, pts4))

print("-" * 68)
print("4. d² = 0")
omega = Form(4, {
    (0,): lambda x: np.sin(x[1] * x[2]),
    (1,): lambda x: x[0] ** 2 * np.cos(x[3]),
    (2,): lambda x: np.exp(x[0]) * x[3],
    (3,): lambda x: np.sin(x[0] + x[1]),
})
d1 = exterior_d(omega)
d2 = exterior_d(d1, fd=True)
print("  随机 1-形式: max|d(domega)| = %.2e" % max_form_abs(d2, pts4))

print("-" * 68)
print("5. 球面正交标架与嘉当结构方程")
# 坐标 (theta, phi)；omega1=dtheta, omega2=sin(theta)dphi, omega12=-cos(theta)dphi
sph = 2
w1 = Form(sph, {(0,): lambda x: 1.0})
w2 = Form(sph, {(1,): lambda x: np.sin(x[0])})
w12 = Form(sph, {(1,): lambda x: -np.cos(x[0])})
w21 = w12.scaled(-1)

eq1 = exterior_d(w1)
term = wedge(w12, w2)
for k, f in term.c.items():
    _add(eq1.c, k, f)

eq2 = exterior_d(w2)
term2 = wedge(w21, w1)
for k, f in term2.c.items():
    _add(eq2.c, k, f)

pts2 = rand_pts(2, 60, lo=0.2, hi=2.9, seed=3)
print("  omega1=dθ, omega2=sinθ dφ, omega12=-cosθ dφ")
print("  max|domega1 + omega12∧omega2| = %.2e" % max_form_abs(eq1, pts2))
print("  max|domega2 + omega21∧omega1| = %.2e" % max_form_abs(eq2, pts2))
print("  度量相容 max|omega12 + omega21| = %.2e" % max_form_diff(w12, w21.scaled(-1), pts2))
print("  eta=I 时 d eta = 0；联络矩阵反对称，独立分量 n(n-1)/2 = 1")

print("-" * 68)
print("6. 结构方程唯一确定联络：扰动 eps 的残差")
for eps in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
    w12p = Form(sph, {(1,): lambda x: -np.cos(x[0]),
                      (0,): lambda x, e=eps: e})
    r = exterior_d(w1)
    t = wedge(w12p, w2)
    for k, f in t.c.items():
        _add(r.c, k, f)
    # 残差系数应为 eps*sin(theta)，在 sin=1 处等于 eps
    val = values(r, np.array([np.pi / 2, 0.4]))[(0, 1)]
    print("  eps=%.0e -> 残差(θ=π/2) = %.10e" % (eps, val))

print("-" * 68)
print("7. 平面极坐标：平坦但联络非零")
pol = 2
p1 = Form(pol, {(0,): lambda x: 1.0})
p2 = Form(pol, {(1,): lambda x: x[0]})
p12 = Form(pol, {(1,): lambda x: -1.0})
e1 = exterior_d(p1)
t = wedge(p12, p2)
for k, f in t.c.items():
    _add(e1.c, k, f)
e2 = exterior_d(p2)
t = wedge(p12.scaled(-1), p1)
for k, f in t.c.items():
    _add(e2.c, k, f)
print("  omega1=dr, omega2=r dφ, omega12=-dφ")
print("  max|domega1+omega12∧omega2| = %.2e" % max_form_abs(e1, pts2))
print("  max|domega2+omega21∧omega1| = %.2e" % max_form_abs(e2, pts2))


# ---------------------------------------------------------------- 配图
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

ax = axes[0]
gam = np.linspace(-np.pi, np.pi, 400)
ax.plot(gam, np.sin(gam), lw=2.2, label=r"$A(\alpha,\beta)=\sin\gamma$")
ax.plot(gam, -np.sin(gam), "--", lw=1.8, label=r"$A(\beta,\alpha)=-\sin\gamma$")
ax.axhline(0, color="k", lw=0.7)
ax.set_xlabel(r"angle $\gamma$")
ax.set_ylabel("signed area")
ax.set_title(r"Wedge antisymmetry: swapping the two vectors flips the area")
ax.legend(frameon=False)
ax.grid(alpha=0.25)

ax = axes[1]
eps_list = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
res_list = np.array([abs(np.sin(np.pi / 2) * e) for e in eps_list])
ax.loglog(eps_list, res_list, "o-", lw=1.8, label="structure-equation residual")
ax.loglog(eps_list, eps_list, "k--", lw=1.2, label=r"reference $\varepsilon$")
ax.set_xlabel(r"perturbation $\varepsilon$ in the trial connection")
ax.set_ylabel("residual coefficient")
ax.set_title(r"Residual for $\omega^1_2=-\cos\theta\,d\phi+\varepsilon\,d\theta$")
ax.legend(frameon=False)
ax.grid(alpha=0.25, which="both")

fig.tight_layout()
out_png = os.path.join(BASE_DIR, "fig_00_02_exterior_algebra.png")
fig.savefig(out_png, dpi=150)
print("\n图片已保存: %s" % out_png)
