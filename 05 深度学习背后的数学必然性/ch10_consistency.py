"""
生成扩散模型漫谈（二十八）：分步理解一致性模型
参考：https://spaces.ac.cn/archives/10633
  - ReFlow: x_t=(1-t)x_0+t x_1, f=x_t-t v, f(x_0,0)=x_0。
  - 分步训练：第 k 步预测上一步的解，以减少"同一输入、多个目标"的轨迹交叉。
  - 共享参数 + EMA 目标 → 一致性训练；训练后可一步生成 x_0=f(x_1,1)。
高斯线性 ReFlow 的流映射 f*(x,t)=κ(t)x 有解析解，便于精确对比。
运行：python ch10_consistency.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

plt.rcParams['axes.unicode_minus'] = False
RNG = np.random.default_rng(0)

SIG2 = np.array([4.0, 0.25])          # 各维数据方差
D = 2


def c_star(t):
    """E[x_0|x_t] 的系数 c_i(t)。"""
    return (1 - t) * SIG2 / ((1 - t) ** 2 * SIG2 + t ** 2)

def a_coef(t):
    """速度场系数：v*(x,t)=(1-c(t))x/t = a(t)x；t→0 时极限为 -1。"""
    if t < 1e-12:
        return -np.ones(D)
    return (1 - c_star(t)) / t

def kappa(t):
    """流映射 f*(x,t)=κ(t)x：从 t 回溯到 0 的缩放系数。"""
    return np.array([np.exp(-quad(lambda s: a_coef(s)[i], 1e-10, t, limit=200)[0])
                     for i in range(D)])

K1 = kappa(1.0)

def kappa_rk4(n=20000):
    """把 dx/dt=a(t)x 从 0 正向积到 1，结果应为 1/κ(1)。"""
    x, h = np.ones(D), 1.0 / n
    for k in range(n):
        s = k * h
        k1 = a_coef(s) * x
        k2 = a_coef(s + h / 2) * (x + h / 2 * k1)
        k3 = a_coef(s + h / 2) * (x + h / 2 * k2)
        k4 = a_coef(s + h) * (x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x

rk = kappa_rk4()
print('=== 流映射系数 κ(1) ===')
print(f'  解析 quad : {K1},  RK4(应为 1/κ): {rk}  (相对误差 {np.abs(rk * K1 - 1).max():.2e})')

# ---------- 1) 精确一致性：沿同一条 ODE 轨迹 ----------
xt = RNG.normal(size=(2000, D)) * 0.7
cons_err = 0.0
for k in range(5):
    ta, tb = k / 5, (k + 1) / 5
    x_tb = xt * kappa(ta) / kappa(tb)        # 同一轨迹上从 ta 走到 tb
    cons_err = max(cons_err, float(np.abs(kappa(tb) * x_tb - kappa(ta) * xt).max()))
print(f'=== 精确一致性 (同一条轨迹) max|f(x_tb)-f(x_ta)| = {cons_err:.2e}')

# ---------- 2) 一致性递推 γ(t) ----------
def gamma_recursion(n):
    """γ(t_k)=γ(t_{k-1})·Cov(x_{t(k-1)},x_tk)/Var(x_tk)，γ(0)=1。"""
    g, g_at = np.ones(D), {0: np.ones(D)}
    for k in range(1, n + 1):
        ta, tb = (k - 1) / n, k / n
        g = g * ((1 - ta) * (1 - tb) * SIG2 + ta * tb) / ((1 - tb) ** 2 * SIG2 + tb ** 2)
        g_at[k] = g.copy()
    return g_at

N = 20000
x1 = RNG.normal(size=(N, D))
x0_flow = x1 * K1

def rel(pred):
    return float(np.mean(np.linalg.norm(pred - x0_flow, axis=1))
                 / np.mean(np.linalg.norm(x0_flow, axis=1)))


print('=== 单步生成：训练网格 n 的影响（ReFlow 一步 Euler 恒为 1.0000） ===')
grids, errs = [2, 4, 8, 16, 32, 64, 128, 256], []
for n in grids:
    g = gamma_recursion(n)[n]
    errs.append(rel(x1 - (1 - g) * x1))       # f(x1,1)=γ(1)x1
    print(f'  n={n:3d}: γ(1)={g.round(4)}, 一步相对误差={errs[-1]:.4f}')

# ---------- 3) 三角不等式上界（沿精确轨迹） ----------
n, G = 64, gamma_recursion(64)
lhs = []
for k in range(1, n + 1):
    ta, tb = (k - 1) / n, k / n
    lhs.append(np.linalg.norm(G[k] * (x1 * K1 / kappa(tb))
                              - G[k - 1] * (x1 * K1 / kappa(ta)), axis=1))
bound, actual = np.sum(lhs, axis=0), np.linalg.norm(G[n] * x1 - x0_flow, axis=1)
print('=== 三角不等式：一步误差 <= 各步一致性残差之和 ===')
print(f'  mean actual={actual.mean():.4f}, mean bound={bound.mean():.4f}, '
      f'actual<=bound 占比={float((actual <= bound + 1e-9).mean()):.3f}')
# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ts = np.linspace(0.01, 1, 120)
kk = np.array([kappa(t) for t in ts])
axes[0].plot(ts, kk[:, 0], 'k-', lw=1.5, label='exact $\\kappa_1(t)$')
axes[0].plot(ts, kk[:, 1], 'k--', lw=1.5, label='exact $\\kappa_2(t)$')
for n_, style in [(4, 'o'), (16, 's')]:
    g_at = gamma_recursion(n_)
    axes[0].plot(np.array(sorted(g_at)) / n_, [g_at[k][0] for k in sorted(g_at)],
                 style, ms=3, alpha=0.8, label=f'recursion n={n_} (dim 1)')
axes[0].set_xlabel('$t$'); axes[0].set_ylabel('$\\kappa(t)$')
axes[0].set_title('(a) consistency recursion vs exact flow map')
axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
axes[1].loglog(grids, errs, 's-', label='consistency model, 1 step')
axes[1].axhline(1.0, color='tab:red', ls='--', label='ReFlow Euler, 1 step')
axes[1].set_xlabel('training grid $n$'); axes[1].set_ylabel('one-step relative error')
axes[1].set_title('(b) finer training grid -> valid one-step generator')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')
plt.tight_layout(); plt.savefig('fig_05_10_consistency.png', dpi=150); plt.close()
print('图片已保存: fig_05_10_consistency.png')
