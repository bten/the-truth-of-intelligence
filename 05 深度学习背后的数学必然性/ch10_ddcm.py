"""
生成扩散模型漫谈（二十九）：用DDPM来离散编码（DDCM）
参考：https://spaces.ac.cn/archives/10711
  - 把 DDPM 每步噪声限制在有限码本 C_t（K 个预采样 N(0,I) 向量）中。
  - 编码 = 条件生成：ε_t = argmax_{ε∈C_t}<ε, x_0-μ̄(x_t)>，用码字补偿残差。
  - K→∞ 应还原 DDPM；严格做法是 softmax 重要性采样，argmax 是其极限。
运行：python ch10_ddcm.py
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
RNG = np.random.default_rng(0)

T = 40                                       # 扩散步数
D = 2
MU = np.array([[2.0, 2.0], [-2.0, 2.0], [-2.0, -2.0], [2.0, -2.0]])
COV = 0.3 * np.eye(D)

# 余弦噪声表：x_t = a_t x_0 + b_t eps
t_grid = np.arange(T + 1)
abar = np.cos(0.5 * np.pi * t_grid / T) ** 2          # a_0=1 ... a_T=0
bbar = np.sqrt(1 - abar ** 2)
alpha = np.ones(T + 1)
alpha[1:] = abar[1:] / abar[:-1]
beta2 = 1 - alpha ** 2


def denoiser(xt, t):
    """E[x_0 | x_t]（高斯混合的解析后验均值）。"""
    a, b = abar[t], bbar[t]
    cov_inv = np.linalg.inv(a ** 2 * COV + b ** 2 * np.eye(D))
    logp, means = [], []
    for mu in MU:
        diff = xt - a * mu                             # (N,D)
        means.append(mu + a * (COV @ cov_inv @ diff.T).T)
        logp.append(-0.5 * np.einsum('ni,ij,nj->n', diff, cov_inv, diff))
    w = np.exp(np.array(logp) - np.max(logp, 0, keepdims=True))
    w /= w.sum(0, keepdims=True)
    return np.einsum('kn,knd->nd', w, np.array(means))


def mu_of_xt(xt, t):
    """DDPM 的 p(x_{t-1}|x_t) 均值 μ(x_t)。"""
    a = abar[t] * bbar[t - 1] ** 2 / bbar[t] ** 2
    b = abar[t - 1] * beta2[t] / bbar[t] ** 2
    return a * xt + b * denoiser(xt, t)


def sigma_of_t(t):
    return np.sqrt(bbar[t - 1] ** 2 * beta2[t] / bbar[t] ** 2)


def rel_err(x_hat, x):
    return float(np.mean(np.linalg.norm(x_hat - x, axis=1))
                 / np.mean(np.linalg.norm(x, axis=1)))


def run(K, mode, n=24):
    """编码 + 解码，返回相对重构误差与平均码长(bits)。"""
    comp = RNG.integers(len(MU), size=n)
    x0 = MU[comp] + RNG.normal(size=(n, D)) * np.sqrt(0.3)
    books = [RNG.normal(size=(K, D)) for _ in range(T + 1)]   # 每步独立码本
    xt = RNG.normal(size=(n, D))                              # 固定的 x_T
    codes = []
    for t in range(T, 1, -1):
        mu = mu_of_xt(xt, t)
        resid = x0 - denoiser(xt, t)                          # 目标残差
        eps = books[t]
        logits = eps @ resid.T                                # (K,n) 内积
        if mode == 'argmax':
            idx = logits.argmax(0)
        else:                                                 # 随机选码（消融）
            idx = RNG.integers(0, K, size=n)
        codes.append(idx)
        xt = mu + sigma_of_t(t) * eps[idx]
    x_hat = mu_of_xt(xt, 1)                                   # σ_1 = 0
    bits = (T - 1) * np.log2(K)
    return rel_err(x_hat, x0), bits, x0, x_hat


print('=== 重构相对误差 vs 码本大小 K（T=%d 步） ===' % T)
print('  K     argmax     random      bits')
Ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
res_arg, res_imp = [], []
for K in Ks:
    e1, bits, _, _ = run(K, 'argmax', n=128)
    e2 = float('nan') if K == 1 else run(K, 'random', n=128)[0]
    res_arg.append(e1); res_imp.append(e2)
    print(f'  {K:4d}  {e1:.4f}     {e2:.4f}       {bits:.1f}')
# K=∞（连续 DDPM 条件采样）作为参照
comp = RNG.integers(len(MU), size=200)
x0 = MU[comp] + RNG.normal(size=(200, D)) * np.sqrt(0.3)
xt = RNG.normal(size=(200, D))
for t in range(T, 1, -1):
    mu = mu_of_xt(xt, t)
    resid = x0 - denoiser(xt, t)
    c = abar[t - 1] * beta2[t] / bbar[t] ** 2
    xt = mu + sigma_of_t(t) * (c * resid / sigma_of_t(t)
                               + RNG.normal(size=(200, D)))
e_cont = float(np.mean(np.linalg.norm(mu_of_xt(xt, 1) - x0, axis=1))
               / np.mean(np.linalg.norm(x0, axis=1)))
print(f'  inf  {e_cont:.4f}     (连续 DDPM 条件采样参照)')

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
axes[0].loglog(Ks, res_arg, 'o-', label='argmax (DDCM)')
axes[0].loglog(Ks, res_imp, 's--', label='random codes (ablation)')
axes[0].axhline(e_cont, color='k', ls=':', label='continuous DDPM')
axes[0].set_xlabel('codebook size K'); axes[0].set_ylabel('relative reconstruction error')
axes[0].set_title('(a) K controls reconstruction fidelity')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, which='both')
_, _, x0s, xhs = run(64, 'argmax', n=200)
axes[1].scatter(x0s[:, 0], x0s[:, 1], s=12, alpha=0.5, label='original $x_0$')
axes[1].scatter(xhs[:, 0], xhs[:, 1], s=12, alpha=0.5, marker='x', label='DDCM reconstruction')
axes[1].set_xlabel('$x$'); axes[1].set_ylabel('$y$')
axes[1].set_title('(b) reconstruction at K=64')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3); axes[1].axis('equal')
plt.tight_layout(); plt.savefig('fig_05_10_ddcm.png', dpi=150); plt.close()
print('图片已保存: fig_05_10_ddcm.png')
