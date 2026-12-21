"""验证 PyTorch-VAE 的数学核心：ELBO 缺口=KL，IWAE 的 K 越大下界越紧。

变分自编码器最大化证据下界
    L_1 = E_q[ log p(x,z) - log q(z|x) ] <= log p(x)
缺口恰是 KL(q(z|x) || p(z|x))。重参数化 z=mu+sigma*eps 让梯度穿过随机节点。

IWAE 用 K 个重要性样本
    L_K = E log (1/K) sum_k p(x,z_k)/q(z_k|x)
由 Jensen 不等式，L_1 <= L_2 <= ... <= log p(x)：K 越大下界越紧。

本脚本在一维高斯模型（p(x|z), p(z), q(z|x) 全是高斯，log p(x) 有闭式）上验证：
1. ELBO <= IWAE(K=5) <= IWAE(K=50) <= log p(x) 单调上升；
2. ELBO 缺口 = KL(q||posterior)（闭式核验）；
3. 重参数化估计的梯度 vs 解析梯度一致。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)

# 一维高斯共轭模型：p(z)=N(0,1), p(x|z)=N(z, sigma_x^2)
sigma_x = 1.0
x_obs = 1.5
# 真实后验 p(z|x)=N(m, s^2)
s2 = 1.0 / (1.0 / 1.0 + 1.0 / sigma_x ** 2)
m = s2 * x_obs / sigma_x ** 2
log_px = -0.5 * np.log(2 * np.pi * (1 + sigma_x ** 2)) - x_obs ** 2 / (2 * (1 + sigma_x ** 2))

# 变分 q(z|x)=N(mu, sigma^2)
mu, sigma = 0.4, 0.7


def log_weight(z):
    """log [p(x,z)/q(z|x)] = log p(x|z) + log p(z) - log q(z|x)"""
    lpz = -0.5 * z ** 2 - 0.5 * np.log(2 * np.pi)
    lpxz = -0.5 * (x_obs - z) ** 2 / sigma_x ** 2 - 0.5 * np.log(2 * np.pi * sigma_x ** 2)
    lqz = -0.5 * (z - mu) ** 2 / sigma ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
    return lpz + lpxz - lqz


def iwae_bound(K, n_samples=200000):
    eps = rng.normal(size=(n_samples, K))
    z = mu + sigma * eps
    lw = log_weight(z)
    # log-mean-exp 稳定
    mx = lw.max(axis=1, keepdims=True)
    return np.mean(mx[:, 0] + np.log(np.mean(np.exp(lw - mx), axis=1)))


Ks = [1, 2, 5, 10, 50]
bounds = [iwae_bound(K) for K in Ks]
print("=== 1. IWAE 单调收紧 ===")
for K, b in zip(Ks, bounds):
    print(f"L_{K:2d} = {b:.6f}  (gap to log p(x) = {log_px - b:.6f})")
print(f"log p(x) (闭式) = {log_px:.6f}")
print(f"单调性 L_1<=L_2<=...<=log p(x): "
      f"{all(bounds[i] <= bounds[i+1] + 1e-4 for i in range(len(bounds)-1)) and bounds[-1] <= log_px + 1e-4}")

# ---- 2. ELBO 缺口 = KL(q||posterior) ----
# KL( N(mu,sigma^2) || N(m,s2) ) = log(sqrt(s2)/sigma) + (sigma^2+(mu-m)^2)/(2 s2) - 1/2
kl = np.log(np.sqrt(s2) / sigma) + (sigma ** 2 + (mu - m) ** 2) / (2 * s2) - 0.5
print("\n=== 2. ELBO 缺口 = KL(q||后验) ===")
print(f"解析 KL(q||p(z|x)) = {kl:.6f}")
print(f"log p(x) - L_1 (MC) = {log_px - bounds[0]:.6f}  (应相等)")

# ---- 3. 重参数化梯度 vs 解析梯度 ----
# L(mu)=E_eps[ log p(x,z) - log q(z|x) ], z=mu+sigma*eps
# 注意 lqz 同时依赖 z 与 mu：d lqz/dmu = (z-mu)/sigma^2 + (-(z-mu)/sigma^2) = 0（抵消）
# 故 dL/dmu = E_eps[ -z - (z-x)/sigma_x^2 ]，解析上 = -(mu-m)/sigma^2
def log_weight_param(z, mu_):
    lpz = -0.5 * z ** 2 - 0.5 * np.log(2 * np.pi)
    lpxz = -0.5 * (x_obs - z) ** 2 / sigma_x ** 2 - 0.5 * np.log(2 * np.pi * sigma_x ** 2)
    lqz = -0.5 * (z - mu_) ** 2 / sigma ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
    return lpz + lpxz - lqz


eps = rng.normal(size=300000)
z = mu + sigma * eps
grad_reparam = np.mean(-z - (z - x_obs) / sigma_x ** 2)
grad_analytic = -(mu - m) / s2
# 有限差分用同一批 eps（路径wise确定性函数），避免噪声淹没
def elbo_mu_fixed(mu_):
    return np.mean(log_weight_param(mu_ + sigma * eps, mu_))

h = 1e-3
grad_fd = (elbo_mu_fixed(mu + h) - elbo_mu_fixed(mu - h)) / (2 * h)
print("\n=== 3. 重参数化梯度核验 ===")
print(f"重参数化梯度 dL/dmu = {grad_reparam:.6f}")
print(f"解析梯度 -(mu-m)/s2 = {grad_analytic:.6f}")
print(f"有限差分梯度 dL/dmu = {grad_fd:.6f}  (三者应相等)")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
ax.plot(range(1, len(bounds) + 1), bounds, 'o-', color='tab:blue', label='IWAE 下界 L_K')
ax.axhline(log_px, color='r', ls='--', label='log p(x) 真值')
ax.set_xlabel('重要性样本数 K'); ax.set_ylabel('下界'); ax.set_xticks(range(1, len(bounds) + 1)); ax.set_xticklabels(Ks)
ax.set_title('(a) IWAE 下界随 K 单调收紧'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
zz = np.linspace(-3, 4, 400)
post = np.exp(-0.5 * (zz - m) ** 2 / s2) / np.sqrt(2 * np.pi * s2)
qv = np.exp(-0.5 * (zz - mu) ** 2 / sigma ** 2) / np.sqrt(2 * np.pi * sigma ** 2)
ax.plot(zz, post, 'k-', lw=2, label='真后验 p(z|x)')
ax.plot(zz, qv, 'tab:orange', lw=2, label=f'变分 q (mu={mu},sigma={sigma})')
ax.fill_between(zz, post, qv, alpha=0.2, color='gray')
ax.set_xlabel('z'); ax.set_title(f'(b) ELBO 缺口 = KL(q||post) = {kl:.3f}'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_04_12_vae_iwae_elbo.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
