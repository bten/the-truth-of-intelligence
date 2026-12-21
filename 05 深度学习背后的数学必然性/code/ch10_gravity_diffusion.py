# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（十三）：从万有引力到扩散模型
参考：https://spaces.ac.cn/archives/9305
  - d 维引力场 F ∝ -(x-y)/|x-y|^d，沿场线即可从远处落到数据点；
  - 升一维到 (x,t) 后源在 t=0 平面，消除球对称，避免模式坍缩；
  - 先验 p(x) ∝ (|x|^2+T^2)^(-(d+1)/2)，可用 ||ε_x||/|ε_t| 采样。
运行：python ch10_gravity_diffusion.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(2)
DATA = np.array([[0.8, 0.6], [-0.9, 0.4], [0.1, -0.9], [1.2, -0.7]])
D = 2


def field(X, t):
    """(d+1) 维场：X=(n,d)，t 为标量或 (n,)，源在 (DATA, 0)。"""
    t = np.asarray(t, dtype=float)
    if t.ndim == 0:
        t = np.full(X.shape[0], float(t))
    out = np.zeros_like(X)
    ft = np.zeros(X.shape[0])
    for x0 in DATA:
        dx = X - x0
        r2 = np.sum(dx ** 2, axis=1) + t ** 2
        w = -1.0 / r2 ** ((D + 1) / 2)
        out += w[:, None] * dx
        ft += w * t
    return out / len(DATA), ft / len(DATA)


def divergence(X, t, h=1e-5):
    """(d+1) 维散度。"""
    def full(xx, tt):
        f, ft = field(xx[None, :], tt)
        return np.concatenate(([ft[0]], f[0]))
    div = (full(X, t + h)[0] - full(X, t - h)[0]) / (2 * h)
    for k in range(D):
        xp, xm = X.copy(), X.copy()
        xp[k] += h
        xm[k] -= h
        div += (full(xp, t)[k + 1] - full(xm, t)[k + 1]) / (2 * h)
    return div


print('=== 源外散度（应恒为 0）===')
errs = []
for _ in range(30):
    X = rng.uniform(-1.5, 1.5, size=(1, D))[0]
    t = rng.uniform(0.4, 2.0)
    f, ft = field(X[None, :], t)
    scale = (np.linalg.norm(f[0]) + abs(ft[0])) / (np.linalg.norm(X) + t)
    errs.append(abs(divergence(X, t)) / scale)
print('  最大归一化散度: %.2e' % max(errs))

print('=== 远场趋近质心场 ===')
center = DATA.mean(axis=0)
snap = []
for R in (2.0, 5.0, 20.0, 100.0):
    errs = []
    for _ in range(50):
        u = rng.normal(size=D)
        u /= np.linalg.norm(u)
        X = R * u
        f, ft = field(X[None, :], 0.0)
        g = -(X - center) / np.linalg.norm(X) ** (D + 1)
        errs.append(np.linalg.norm(f[0] - g) / np.linalg.norm(g))
    snap.append((R, np.mean(errs)))
    print('  R=%5.0f 相对误差=%.4f' % (R, np.mean(errs)))

print('=== 先验采样：r=||eps_x||/|eps_t| 的分布 ===')
n = 400000
eps = rng.normal(size=(n, D + 1))
r_emp = np.linalg.norm(eps[:, :D], axis=1) / np.abs(eps[:, D])
for r0 in (0.5, 1.0, 2.0, 4.0):
    cdf_emp = np.mean(r_emp <= r0)
    cdf_th = 1 - 1 / np.sqrt(1 + r0 ** 2)          # d=2 时的理论 CDF
    print('  r=%.1f 经验CDF=%.4f 理论=%.4f 偏差=%.4f'
          % (r0, cdf_emp, cdf_th, abs(cdf_emp - cdf_th)))
print('  r 的中位数: 经验=%.4f 理论=%.4f' % (np.median(r_emp), np.sqrt(3)))

print('=== 模式坍缩：球壳内部场 ===')
ns = 40000
u = rng.normal(size=(ns, 3))
u /= np.linalg.norm(u, axis=1, keepdims=True)      # 三维单位球面均匀源
probe = rng.normal(size=(20, 3))
probe *= (rng.uniform(0.1, 0.6, size=(20, 1)) / np.linalg.norm(probe, axis=1, keepdims=True))
radii, mags = [], []
for p in probe:
    F = np.zeros(3)
    for s in u:
        d = p - s
        F += -d / np.linalg.norm(d) ** 3
    F /= ns
    radii.append(np.linalg.norm(p)); mags.append(np.linalg.norm(F))
p_out = np.array([0.0, 0.0, 1.5])
F_out = np.mean([-(p_out - s) / np.linalg.norm(p_out - s) ** 3 for s in u], axis=0)
print('  球壳内 |F| 最大值: %.2e（半径 %.2f）' % (max(mags), radii[int(np.argmax(mags))]))
print('  壳外 r=1.5 处 |F| = %.4f，内外比 = %.2f%%'
      % (np.linalg.norm(F_out), 100 * max(mags) / np.linalg.norm(F_out)))
print('  平面源在 (0,0,0.5) 处的 F_t: %.4f（非零，不会抵消）'
      % field(np.array([[0.0, 0.0]]), 0.5)[1][0])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
gx, gy = np.meshgrid(np.linspace(-2, 2, 17), np.linspace(-2, 2, 17))
t0 = 0.5
fx, fy = np.zeros_like(gx), np.zeros_like(gy)
for i in range(gx.shape[0]):
    for j in range(gx.shape[1]):
        f, _ = field(np.array([[gx[i, j], gy[i, j]]]), t0)
        fx[i, j], fy[i, j] = f[0]
axes[0].streamplot(gx, gy, fx, fy, color='teal', density=1.2)
axes[0].scatter(DATA[:, 0], DATA[:, 1], color='crimson', zorder=5, s=30)
axes[0].set_title('(a) t=%.1f 平面上的场线' % t0)
axes[0].set_xlabel('$x_1$'); axes[0].set_ylabel('$x_2$')

axes[1].loglog([s[0] for s in snap], [s[1] for s in snap], 'o-')
axes[1].set_xlabel('半径 R'); axes[1].set_ylabel('与质心场的相对误差')
axes[1].set_title('(b) 远场等价于质心')
axes[1].grid(alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('fig_05_10_gravity_diffusion.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_gravity_diffusion.png')
