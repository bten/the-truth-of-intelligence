"""
外微分（二）：微分不微、几何意义与有力的计算 —— 数值验证
参考：苏剑林《外微分浅谈》4-7
  https://spaces.ac.cn/archives/4059
  https://spaces.ac.cn/archives/4062
  https://spaces.ac.cn/archives/4065
  https://spaces.ac.cn/archives/4076

核验：
  1. Green 公式 ∮Pdx+Qdy=∫∫(Q_x-P_y)dxdy 的边界积分与面积分，
     两者误差都随网格 N 按 O(N^-2) 下降；
  2. 球冠上的 Stokes 公式 ∮ω=∫dω（ω=x dy-y dx，dω=2 dx∧dy）；
  3. 活动标架法算二维球面曲率：R^1_2=dω^1_2=sinθ dθ∧dφ，
     与 K=1/a² 对比；
  4. d 与 grad/curl/div 的对应，以及 d²=0 等价于 div curl=0。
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


def cstep(f, x, k, h=CS_H):
    """复步长偏导，f 必须对标量返回标量且解析。"""
    xc = np.array([complex(v) for v in x])
    xc[k] += 1j * h
    return float(np.imag(f(xc)) / h)


def fdiff(f, x, k, h=1e-4):
    xp = np.array(x, dtype=float)
    xm = np.array(x, dtype=float)
    xp[k] += h
    xm[k] -= h
    return (f(xp) - f(xm)) / (2 * h)


def trapz(y, x):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x) / 2))


# ---------------------------------------------------------------- 1. Green
print("=" * 68)
print("1. Green 公式：边界积分 vs 面积分")
P = lambda x, y: -x * y ** 3
Q = lambda x, y: x ** 3 * y ** 2
integrand = lambda x, y: 3 * x ** 2 * y ** 2 + 3 * x * y ** 2
EXACT = 4.0 / 3.0


def green_boundary(N):
    t = np.linspace(-1.0, 1.0, N + 1)
    total = 0.0
    total += trapz(P(t, -1.0), t)          # bottom, left -> right
    total += trapz(Q(1.0, t), t)           # right, bottom -> top
    total += trapz(P(t[::-1], 1.0), t[::-1])  # top, right -> left
    total += trapz(Q(-1.0, t[::-1]), t[::-1])  # left, top -> bottom
    return total


def green_area(N):
    h = 2.0 / N
    xs = -1.0 + (np.arange(N) + 0.5) * h
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return float(np.sum(integrand(X, Y)) * h * h)


Ns = np.array([4, 8, 16, 32, 64, 128])
eb, ea = [], []
for N in Ns:
    b = green_boundary(int(N))
    a = green_area(int(N))
    eb.append(abs(b - EXACT))
    ea.append(abs(a - EXACT))
    print("  N=%3d  边界积分=%.12f (误差 %.2e)  面积分=%.12f (误差 %.2e)"
          % (N, b, abs(b - EXACT), a, abs(a - EXACT)))
sb = np.polyfit(np.log(Ns[1:]), np.log(eb[1:]), 1)[0]
sa = np.polyfit(np.log(Ns[1:]), np.log(ea[1:]), 1)[0]
print("  收敛阶: 边界 %.4f，面积 %.4f（理论值 -2）" % (sb, sa))
print("  误差比 (N 翻倍): 边界 %.2f，面积 %.2f（理论值 4）"
      % (eb[0] / eb[1], ea[0] / ea[1]))

# ---------------------------------------------------------------- 2. Stokes
print("-" * 68)
print("2. 球冠上的 Stokes 公式")
domega = cstep(lambda z: z[0], [0.3, 0.4, 0.5], 0) - cstep(
    lambda z: -z[1], [0.3, 0.4, 0.5], 1)
print("  omega=x dy - y dx 的 domega 系数（应为 2）: %.16f" % domega)

for z0 in [0.0, 0.5, 0.9]:
    r = np.sqrt(1.0 - z0 ** 2)
    phi = np.linspace(0.0, 2.0 * np.pi, 4001)
    boundary = trapz(np.full_like(phi, r ** 2), phi)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    s = 0.5 * r * (nodes + 1.0)
    ws = 0.5 * r * weights
    cap = 2.0 * np.pi * np.sum(2.0 * s * ws)
    print("  z0=%.1f: 边界 ∮omega=%.12f  cap ∫domega=%.12f  误差 %.2e"
          % (z0, boundary, cap, abs(boundary - cap)))

# ---------------------------------------------------------------- 3. 曲率
print("-" * 68)
print("3. 活动标架算球面曲率")
print("  omega1=a dθ, omega2=a sinθ dφ, omega12=-cosθ dφ")
print("  R^1_2=domega12+omega1_a∧omega^a_2=sinθ dθ∧dφ")


def curvature(a, theta):
    # domega12 的 dθ∧dφ 系数：∂θ(-cosθ)=sinθ
    dcoef = cstep(lambda x: -np.cos(x[0]), [theta, 0.3], 0)
    area = a * a * np.sin(theta)  # omega1∧omega2 的系数
    return dcoef / area


for a in [1.0, 2.0, 3.0]:
    th = np.linspace(0.3, 2.8, 60)
    K = np.array([curvature(a, t) for t in th])
    print("  a=%.1f: K 数值=%.12f  精确 1/a²=%.12f  max误差=%.2e"
          % (a, K[60 // 2], 1.0 / a ** 2, np.max(np.abs(K - 1.0 / a ** 2))))
print("  单位球 θ=0.4/1.2/2.0 处 K=%.12f/%.12f/%.12f"
      % (curvature(1.0, 0.4), curvature(1.0, 1.2), curvature(1.0, 2.0)))

# ---------------------------------------------------------------- 4. grad/curl/div
print("-" * 68)
print("4. d 与 grad/curl/div 的统一")
A0 = lambda x: np.exp(x[0] * x[1]) + np.sin(x[2])
A1 = lambda x: np.cos(x[1] * x[2]) + x[0] * x[2]
A2 = lambda x: np.sin(x[0] * x[2]) + x[1] ** 2
f = lambda x: np.exp(x[0] * x[1]) + np.sin(x[2])


def curl0(x):
    return cstep(A2, x, 1) - cstep(A1, x, 2)


def curl1(x):
    return cstep(A0, x, 2) - cstep(A2, x, 0)


def curl2(x):
    return cstep(A1, x, 0) - cstep(A0, x, 1)


def curl0_fd(x):
    return fdiff(A2, x, 1) - fdiff(A1, x, 2)


def curl1_fd(x):
    return fdiff(A0, x, 2) - fdiff(A2, x, 0)


def curl2_fd(x):
    return fdiff(A1, x, 0) - fdiff(A0, x, 1)


rng = np.random.default_rng(7)
pts = rng.uniform(0.2, 1.0, size=(50, 3))
err_grad = 0.0
err_curl = 0.0
err_div = 0.0
for x in pts:
    # 0-形式 -> grad（复步长与中心差分两种算法互校）
    for k in range(3):
        err_grad = max(err_grad, abs(cstep(f, x, k) - fdiff(f, x, k)))
    # 1-形式 -> curl：F23=curl_x, F13=-curl_y, F12=curl_z
    F01 = cstep(A1, x, 0) - cstep(A0, x, 1)
    F02 = cstep(A2, x, 0) - cstep(A0, x, 2)
    F12 = cstep(A2, x, 1) - cstep(A1, x, 2)
    err_curl = max(err_curl, abs(F12 - curl0_fd(x)),
                   abs(-F02 - curl1_fd(x)), abs(F01 - curl2_fd(x)))
    # 2-形式 B1 dx2∧dx3 + B2 dx3∧dx1 + B3 dx1∧dx2 -> div
    B1 = lambda z: z[0] * z[1]
    B2 = lambda z: z[1] * z[2]
    B3 = lambda z: z[2] * z[0]
    div_num = cstep(B1, x, 0) + cstep(B2, x, 1) + cstep(B3, x, 2)
    err_div = max(err_div, abs(div_num - (x[1] + x[2] + x[0])))
print("  50 个随机点: max|df-grad f|=%.2e" % err_grad)
print("  max|d(1-形式)-curl|=%.2e" % err_curl)
print("  max|d(2-形式)-div|=%.2e" % err_div)

# d²=0 与 div curl=0
err_d2 = 0.0
err_divcurl = 0.0
for x in pts:
    # d(dA) 的 3-形式分量，用中心差分核验二阶导
    def F(i, j, z):
        fi = [A0, A1, A2][i]
        fj = [A0, A1, A2][j]
        return cstep(fj, z, i) - cstep(fi, z, j)

    # (d(dA))_012 = ∂0 F12 - ∂1 F02 + ∂2 F01
    val = (fdiff(lambda z: F(1, 2, z), x, 0)
           - fdiff(lambda z: F(0, 2, z), x, 1)
           + fdiff(lambda z: F(0, 1, z), x, 2))
    err_d2 = max(err_d2, abs(val))
    err_divcurl = max(err_divcurl,
                      abs(fdiff(curl0, x, 0) + fdiff(curl1, x, 1) + fdiff(curl2, x, 2)))
print("  max|d(dA)|=%.2e（中心差分）" % err_d2)
print("  max|div curl A|=%.2e（中心差分）" % err_divcurl)

x0 = np.array([0.3, 0.5, 0.7])
print("  点 (0.3,0.5,0.7): curl A=(%.6f, %.6f, %.6f)"
      % (curl0(x0), curl1(x0), curl2(x0)))


# ---------------------------------------------------------------- 配图
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

ax = axes[0]
ax.loglog(Ns, eb, "o-", lw=1.8, label="boundary integral")
ax.loglog(Ns, ea, "s-", lw=1.8, label="area integral")
ax.loglog(Ns, 3.0 / Ns ** 2, "k--", lw=1.2, label=r"reference $N^{-2}$")
ax.set_xlabel("grid $N$")
ax.set_ylabel("error vs exact $4/3$")
ax.set_title("Green's theorem: both errors decay as $N^{-2}$")
ax.legend(frameon=False)
ax.grid(alpha=0.25, which="both")

ax = axes[1]
aa = np.linspace(0.6, 3.0, 25)
KK = np.array([curvature(a, 0.9) for a in aa])
ax.plot(aa, KK, "o", ms=5, label="moving-frame $K$")
ax.plot(aa, 1.0 / aa ** 2, "k-", lw=1.4, label=r"$1/a^2$")
ax.set_xlabel("sphere radius $a$")
ax.set_ylabel("Gaussian curvature $K$")
ax.set_title(r"$R^1{}_2=\sin\theta\,d\theta\wedge d\phi\ \Rightarrow\ K=1/a^2$")
ax.legend(frameon=False)
ax.grid(alpha=0.25)

fig.tight_layout()
out_png = os.path.join(BASE_DIR, "fig_00_02_exterior_calculus.png")
fig.savefig(out_png, dpi=150)
print("\n图片已保存: %s" % out_png)
