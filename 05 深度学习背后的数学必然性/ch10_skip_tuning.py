"""
生成扩散模型漫谈（二十四）：少走捷径，更快到达（Skip Tuning）
参考：https://spaces.ac.cn/archives/10077
  - Skip Connection 是线性正则项：权重越大，U-Net 越接近线性/浅层模型。
  - 加速采样（Euler，m 步）让采样映射"过度收缩"，丢掉非线性/细节自由度。
  - 把 Skip 权重统一乘 rho<1，等于加大主干的相对份额，把非线性补回来。
  - 对线性收缩 v=-cx 可以精确求解补偿量：rho*(m)=(m/(cT))(1-e^{-cT/m})=1-cT/(2m)+O(m^-2)，
    即"步数越多、要补的越少"。
用 U-Net 输出非线性度、Euler 增益缺陷与三次非线性项做数值核验。
运行：python ch10_skip_tuning.py
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
RNG = np.random.default_rng(0)
K, D = 5, 6                      # K 条 skip connection
W = [RNG.normal(0, 2.5 / np.sqrt(D), (D, D)) for _ in range(K)]


def unet(x, rho_bottom):
    """y = rho_bar * x + sum_k h_k：rho_bar*x 是线性 skip 通路，h_k 是非线性主干。"""
    rho = np.linspace(1.0, rho_bottom, K)
    h, out = x, np.zeros_like(x)
    for k in range(K):
        h = np.tanh(h @ W[k])
        out = out + h / K
    return rho.mean() * x + out


def nonlinearity(f, xs):
    """相对非线性度：输出对最优仿射拟合的残差能量占比（尺度无关）。"""
    ys = f(xs)
    A = np.hstack([xs, np.ones((len(xs), 1))])
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    return float(np.mean((ys - A @ coef) ** 2) / np.mean(ys ** 2))


# ---------- 1) Skip 权重控制线性度 ----------
print('=== 1) Skip 权重越小，模型越非线性（K=5，线性插值） ===')
xs = RNG.standard_normal((4000, D))
for rb in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
    print(f'  rho_bottom={rb:.1f}: 相对非线性度={nonlinearity(lambda z: unet(z, rb), xs):.4f}')
print(f'  K=5 时等效线性系数 = (1+rho_bottom)/2，'
      f'rho_bottom=0.6 -> {np.mean(np.linspace(1, 0.6, K)):.4f}')

# ---------- 2) 线性收缩的 Euler 增益缺陷 ----------
C, ALPHA, T = 1.0, 0.2, 1.0
print('=== 2) m 步 Euler 的增益 (1-cT/m)^m 总是小于精确值 e^{-cT} ===')
print('   m      Euler 增益   精确增益    ln(比)     -cT/(2m)')
for m in [2, 4, 8, 16, 64]:
    g_e = (1 - C * T / m) ** m
    print(f'  {m:3d}   {g_e:.6f}    {np.exp(-C * T):.6f}  '
          f'{m*np.log1p(-C*T/m)+C*T:+.5f}   {-C*T/(2*m):+.5f}')

# ---------- 3) 补偿量的解析解：rho* = (m/cT)(1-e^{-cT/m}) ----------
print('=== 3) 精确补偿：rho*(m) = (m/cT)(1-e^{-cT/m}) -> 1 - cT/(2m) ===')
ms = np.array([1, 2, 4, 8, 16, 64, 256])
rho_ana = (ms / (C * T)) * (1 - np.exp(-C * T / ms))
for m, r in zip(ms, rho_ana):
    print(f'  m={m:3d}: rho*={r:.6f}, 1-cT/(2m)={1-C*T/(2*m):.6f}, '
          f'2m(1-rho*)/(cT)={2*m*(1-r)/(C*T):.4f}')

# ---------- 4) 加三次非线性项：rho* 数值解与"同目标下的线性补偿"对比 ----------
print('=== 4) 非线性越强，需要的补偿越大（rho* 更小） ===')
xt = np.linspace(0.2, 0.9, 15)
H = 1e-7
results = {}


def exact_flow(xT, cc=C):
    uT = xT ** 2 / (1 + ALPHA * xT ** 2)
    u0 = 1.0 / ((1.0 / uT + ALPHA / cc) * np.exp(2 * cc * T) - ALPHA / cc)
    return np.sign(xT) * np.sqrt(np.maximum(u0, 1e-300))


def euler(xT, m, rho, gain=False):
    x, g, h = xT.copy(), np.ones_like(xT), T / m
    for _ in range(m):
        if gain:
            g = g * (1 - h * (C * rho + 3 * ALPHA * x ** 2))
        x = x + h * (-C * rho * x - ALPHA * x ** 3)
    return (x, g) if gain else x


def solve_rho(m, target):
    if np.mean(euler(xt, m, 1.0, True)[1]) >= target:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if np.mean(euler(xt, m, mid, True)[1]) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


for al in [0.0, 0.1, 0.2, 0.4]:
    ALPHA = al
    target = np.mean((exact_flow(xt + H) - exact_flow(xt - H)) / (2 * H))
    row = []
    for m in [2, 4, 8]:
        r_lin = (m / (C * T)) * (1 - target ** (1.0 / m))    # 同一目标下线性场的补偿
        r_num = solve_rho(m, target)
        row.append(f'm={m}: num={r_num:.4f}/lin={r_lin:.4f}')
    results[al] = (target, row)
    print(f'  alpha={al:.1f} (target gain={target:.4f}): ' + ', '.join(row))
ALPHA = 0.2

# ---------- 5) K 条 skip 的线性插值：只需把缺口放大一倍 ----------
print('=== 5) K=5 时 rho_bottom = 2*rho* - 1 与统一 rho* 给出同一增益 ===')
ALPHA = 0.2
target = results[0.2][0]
for m in [2, 4, 8]:
    r_uni = solve_rho(m, target)
    rb = 2 * r_uni - 1
    eff = np.mean(np.linspace(1, rb, K))
    print(f'  m={m}: rho*={r_uni:.6f}, rho_bottom={rb:.6f}, '
          f'插值平均={eff:.6f}, 偏差={abs(eff-r_uni):.1e}')

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for m in [2, 4, 8, 16]:
    rr = np.linspace(0.3, 1.0, 60)
    axes[0].plot(rr, [np.mean(euler(xt, m, r, True)[1]) for r in rr], lw=1.4, label=f'm={m}')
axes[0].axhline(target, color='k', ls=':', lw=1.2, label='exact gain')
axes[0].set_xlabel('skip weight $\\rho$'); axes[0].set_ylabel('Euler gain')
axes[0].set_title('(a) gain deficit vs step count')
axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

axes[1].semilogx(ms, rho_ana, 'o-', label='$\\rho^*$ exact (linear flow)')
axes[1].semilogx(ms, 1 - C * T / (2 * ms), 'k--', lw=1, label='$1-cT/(2m)$')
for al, mk in [(0.2, 's'), (0.4, '^')]:
    ALPHA = al
    tar = results[al][0]
    mm = [2, 4, 8]
    axes[1].semilogx(mm, [solve_rho(m, tar) for m in mm], mk, ms=5, alpha=0.85,
                     label=f'cubic $\\alpha$={al}')
ALPHA = 0.2
axes[1].set_xlabel('NFE $m$'); axes[1].set_ylabel('$\\rho^*$')
axes[1].set_title('(b) required correction shrinks like $1/m$')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_05_10_skip_tuning.png', dpi=150)
plt.close()
print('图片已保存: fig_05_10_skip_tuning.png')
