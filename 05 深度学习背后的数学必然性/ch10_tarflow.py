"""
细水长flow之TARFLOW：流模型满血归来？
参考：https://spaces.ac.cn/archives/10667
  - Flow 用可逆映射 x=g(z) 建模：-log q(x)=-log q(f(x))-log|det ∂f/∂x|。
  - 多块仿射耦合的雅可比是三角阵，log|det|=Σγ，可逆性与行列式都可算。
  - TARFLOW：空间维度 Patchify + 因果 Transformer，并在采样后加一步去噪。
运行：python ch10_tarflow.py
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
RNG = np.random.default_rng(0)

# ---------- 1) 多块仿射耦合：可逆性 + log|det| ----------
D = 6
params = []
for k in range(1, D):
    params.append((RNG.normal(size=k) * 0.5, RNG.normal() * 0.2,   # γ 的 w, c
                   RNG.normal(size=k) * 0.5, RNG.normal() * 0.2))  # β 的 w, c


def coupling_forward(x):
    h = np.empty_like(x)
    h[:, 0] = x[:, 0]
    logdet = np.zeros(len(x))
    for k in range(1, D):
        wg, cg, wb, cb = params[k - 1]
        g = x[:, :k] @ wg + cg                 # γ_k(x_{<k})
        b = x[:, :k] @ wb + cb                 # β_k(x_{<k})
        h[:, k] = np.exp(g) * x[:, k] + b
        logdet += g
    return h, logdet


def coupling_inverse(h):
    x = np.empty_like(h)
    x[:, 0] = h[:, 0]
    for k in range(1, D):
        wg, cg, wb, cb = params[k - 1]
        g = x[:, :k] @ wg + cg                 # 逆运算只能顺序进行：依赖已恢复的 x_{<k}
        b = x[:, :k] @ wb + cb
        x[:, k] = np.exp(-g) * (h[:, k] - b)
    return x

xs = RNG.normal(size=(64, D))
hs, logdet = coupling_forward(xs)
roundtrip = float(np.abs(coupling_inverse(hs) - xs).max())

# 有限差分雅可比的行列式，与 Σγ 对比
x1, eps = xs[0], 1e-6
h0 = coupling_forward(x1[None])[0][0]
J = np.array([(coupling_forward((x1 + eps * np.eye(D)[j])[None])[0][0]
               - h0) / eps for j in range(D)]).T
logdet_fd = float(np.log(abs(np.linalg.det(J))))
logdet_err = abs(logdet_fd - logdet[0]) / abs(logdet[0])

print('=== 仿射耦合 ===')
print(f'  round-trip max |x-g^{-1}(g(x))| = {roundtrip:.2e}')
print(f'  log|det J| = {logdet_fd:.6f} (Σγ = {logdet[0]:.6f}), rel err = {logdet_err:.2e}')
# ---------- 2) 采样后的去噪：x = y + σ²∇_y log q(y) ----------
# 用高斯 q=N(0,Σ) 检验恒等式，此时最优去噪器有解析式 E[x|y]=Σ(Σ+σ²I)^{-1}y
A = RNG.normal(size=(3, 3)) * 0.7
Sigma = A @ A.T + 0.1 * np.eye(3)


def oracle_denoise(y, sigma):
    return y @ (Sigma @ np.linalg.inv(Sigma + sigma ** 2 * np.eye(3))).T

sig_list = [0.1, 0.3, 0.5, 1.0, 2.0]
errs, mse_naive, mse_denoise, mse_oracle = [], [], [], []
x_clean = RNG.multivariate_normal(np.zeros(3), Sigma, size=40000)
for s in sig_list:
    y = x_clean + RNG.normal(size=x_clean.shape) * s
    grad_logq = -y @ np.linalg.inv(Sigma + s ** 2 * np.eye(3)).T   # ∇log q(y)
    r = y + s ** 2 * grad_logq                                     # TARFLOW 去噪
    orc = oracle_denoise(y, s)
    errs.append(float(np.abs(r - orc).max()))
    mse_naive.append(float(np.mean((y - x_clean) ** 2)))
    mse_denoise.append(float(np.mean((r - x_clean) ** 2)))
    mse_oracle.append(float(np.mean((orc - x_clean) ** 2)))
print('=== 采样后去噪 x=y+σ²∇log q(y) ===')
print(f'  max |r(y) - E[x|y]| 在 σ=0.5 时 = {errs[2]:.2e}')
for i, s in enumerate(sig_list):
    print(f'  σ={s:.1f}: MSE(y)={mse_naive[i]:.3f}, MSE(denoised)={mse_denoise[i]:.3f}')

# ---------- 3) Patchify + 打乱：局部相关性的破坏程度 ----------
L, rho = 256, 0.95
field = np.zeros(L)
for i in range(1, L):
    field[i] = rho * field[i - 1] + RNG.normal() * 0.3
field_p = field[RNG.permutation(L)]


def autocorr(v, max_lag=10):
    v = (v - v.mean()) / v.std()
    return np.array([np.mean(v[:-k] * v[k:]) for k in range(1, max_lag + 1)])

ac_raw, ac_perm = autocorr(field), autocorr(field_p)
print('=== Patchify/打乱 对局部相关性的影响 ===')
print(f'  lag-1 autocorr: 原始 {ac_raw[0]:.4f}, 打乱后 {ac_perm[0]:.4f}')
print(f'  平均 |autocorr|: 原始 {np.abs(ac_raw).mean():.4f}, 打乱后 {np.abs(ac_perm).mean():.4f}')
# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
lags = np.arange(1, 11)
axes[0].plot(lags, ac_raw, 'o-', label='before shuffle (image order)')
axes[0].plot(lags, ac_perm, 's--', label='after random permutation')
axes[0].axhline(0, color='k', lw=0.8)
axes[0].set_xlabel('lag'); axes[0].set_ylabel('autocorrelation')
axes[0].set_title('(a) patchify/shuffle decorrelates')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
axes[1].loglog(sig_list, mse_naive, 'o-', label='raw $y$ (no denoise)')
axes[1].loglog(sig_list, mse_denoise, 's-', label='$y+\\sigma^2\\nabla\\log q(y)$')
axes[1].loglog(sig_list, mse_oracle, 'k:', label='E[x|y] (oracle)')
axes[1].set_xlabel('noise level $\\sigma$'); axes[1].set_ylabel('MSE')
axes[1].set_title('(b) TARFLOW denoising step')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')
plt.tight_layout(); plt.savefig('fig_05_10_tarflow.png', dpi=150); plt.close()
print('图片已保存: fig_05_10_tarflow.png')
