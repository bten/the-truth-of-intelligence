# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（九）：条件控制生成结果
参考：https://spaces.ac.cn/archives/9257
  - 贝叶斯分解 p(x_{t-1}|x_t,y) ∝ p(x_{t-1}|x_t)p(y|x_{t-1})；
  - 泰勒展开+配方得到均值修正项 σ_t^2 γ ∇log p(y|x_t)（Classifier-Guidance）；
  - 用 γ 的幂律解释并不严格，因为 ∇log Z(x_t) 并不为零。
运行：python ch10_conditional_generation.py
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

rng = np.random.default_rng(6)
T = 200
idx = np.arange(T + 1)
abar = np.cos(0.5 * np.pi * idx / T) ** 2
bbar = np.sqrt(1 - abar ** 2)
MU = np.array([-1.0, 1.0])


def post_mean(xt, t):
    v = bbar[t] ** 2 + abar[t] ** 2 * 0.25
    lp = -0.5 * (xt - abar[t] * MU[:, None]) ** 2 / v
    lp = lp - lp.max(axis=0)
    w = np.exp(lp)
    w /= w.sum(axis=0)
    mu_i = MU[:, None] + (abar[t] * 0.25 / v) * (xt[None, :] - abar[t] * MU[:, None])
    return w[0] * mu_i[0] + w[1] * mu_i[1]


def grad_log_py(xt, t):
    """噪声感知分类器 p(y=1|x_t)=sigmoid(2 abar_t x_t / v) 的对数梯度。"""
    v = bbar[t] ** 2 + abar[t] ** 2 * 0.25
    logit = 2 * abar[t] * xt / v
    p = np.where(logit >= 0, 1 / (1 + np.exp(-np.abs(logit))),
                 np.exp(-np.abs(logit)) / (1 + np.exp(-np.abs(logit))))
    return (1 - p) * 2 * abar[t] / v


def step(xt, t, gamma, eps):
    xhat = post_mean(xt, t)
    alpha = abar[t] / abar[t - 1]
    beta2 = 1 - alpha ** 2
    mean = (alpha * bbar[t - 1] ** 2 / bbar[t] ** 2) * xt \
        + (abar[t - 1] * beta2 / bbar[t] ** 2) * xhat
    var = bbar[t - 1] ** 2 * beta2 / bbar[t] ** 2
    return mean + var * gamma * grad_log_py(xt, t) + np.sqrt(var) * eps


# 1) 单步位移 = σ_t^2 γ ∇log p(y|x_t)
t = 60
n = 100000
xt = abar[t] * rng.normal(size=n) + bbar[t] * rng.normal(size=n)
eps = rng.normal(size=n)
for g in (1.0, 3.0):
    d = step(xt, t, g, eps) - step(xt, t, 0.0, eps)
    var = bbar[t - 1] ** 2 * (1 - (abar[t] / abar[t - 1]) ** 2) / bbar[t] ** 2
    err = np.max(np.abs(d - var * g * grad_log_py(xt, t))) / (var * g)
    print('γ=%.1f 单步位移与 σ^2γ∇logp 的最大相对偏差: %.2e' % (g, err))

# 2) 全采样：γ 控制类别相关性与多样性
print('=== γ 对 y=1 的生成结果 ===')
print('  γ      x>0 比例   标准差')
rows = []
for g in (0.0, 1.0, 2.0, 4.0, 8.0):
    x = rng.normal(size=4000)
    for tt in range(T, 1, -1):
        x = step(x, tt, g, rng.normal(size=x.size))
    x = post_mean(x, 1)
    acc, sd = np.mean(x > 0), x.std()
    rows.append((g, acc, sd))
    print('  %.1f     %.4f     %.4f' % (g, acc, sd))

# 3) 幂律解释的漏洞：∂x log Z 不为零
print('=== 幂律 tilt 的归一化项 ===')
for g in (1.0, 2.0, 4.0):
    x = np.linspace(-1, 1, 2001)
    p = 1 / (1 + np.exp(-8 * x))
    Z = p ** g + (1 - p) ** g
    dlogZ = np.gradient(np.log(Z), x)
    print('  γ=%.1f  max|∂x log Z| = %.4f（若为常数则应为 0）'
          % (g, np.max(np.abs(dlogZ))))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
gammas = [r[0] for r in rows]
axes[0].plot(gammas, [r[1] for r in rows], 'o-', color='teal')
axes[0].set_xlabel(r'$\gamma$'); axes[0].set_ylabel('生成 x>0 的比例')
axes[0].set_title('(a) 条件相关性随 γ 增强')
axes[0].grid(alpha=0.3)
axes[1].plot(gammas, [r[2] for r in rows], 's-', color='darkorange')
axes[1].set_xlabel(r'$\gamma$'); axes[1].set_ylabel('生成样本标准差')
axes[1].set_title('(b) 多样性随 γ 下降')
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_conditional_generation.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_conditional_generation.png')
