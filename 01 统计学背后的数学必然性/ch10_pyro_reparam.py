"""
Pyro 深度概率编程——ELBO 与重参数化技巧

依据仓库：pyro-ppl/pyro（Bingham et al., JMLR 2019）
核心：
  变分推断把"求后验积分"变成"优化一个分布 q_φ(z)≈p(z|x)"：
      ELBO(φ) = E_{q_φ}[ log p(x,z) - log q_φ(z) ]  →  最大化
  难点：E_{q_φ}[·] 含参数 φ，直接采样不可微。
  重参数化技巧：把随机性外置——z = φ_m + φ_s·ε, ε~N(0,1) 固定，
      则 ∇_φ E_{q_φ}[f] = E_ε[ ∇_φ f(g_φ(ε)) ]，路径可微。
  这是把概率图模型接入深度学习反向传播的桥梁（Pyro SVI 的核心）。

本脚本用纯 NumPy 验证：
  1) 重参数化的可微性：ELBO(φ) 对 φ 的梯度用有限差分可靠获得（路径光滑）；
  2) 重参数化 vs 得分函数（REINFORCE）估计器的方差对比——前者显著更低；
  3) 变分推断拟合共轭高斯后验：ELBO 上升，q 逼近解析后验。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(23)

# 贝叶斯一维高斯：先验 p(μ)=N(0,1)，似然 x_i~N(μ,0.5²)
data = rng.normal(loc=1.2, scale=0.5, size=20)
sigma, n = 0.5, len(data)
softplus = lambda x: np.log1p(np.exp(x))
inv_softplus = lambda s: np.log(np.exp(s) - 1)

def log_joint(mu):
    return -0.5*mu**2 - 0.5/sigma**2 * np.sum((data - mu)**2)

# 共轭真后验
s2 = 1.0 / (1.0 + n/sigma**2)
m_true = s2 * (data.sum()/sigma**2)
print(f"真后验：μ|x ~ N({m_true:.4f}, {np.sqrt(s2):.4f}²)")

def elbo_reparam(phi_m, phi_logs, eps):
    """重参数化 ELBO：μ = φ_m + φ_s·ε，ε 固定 → 对 φ 是光滑可微函数。"""
    phi_s = softplus(phi_logs)
    mus = phi_m + phi_s * eps
    log_q = -0.5*eps**2 - np.log(phi_s) - 0.5*np.log(2*np.pi)
    lj = np.array([log_joint(u) for u in mus])
    return np.mean(lj - log_q)

# ============ 1) 可微性：ELBO 梯度用有限差分可靠获得 ============
phi_m, phi_logs = 0.5, inv_softplus(0.8)
eps = rng.normal(size=20000)
E0 = elbo_reparam(phi_m, phi_logs, eps)
h = 1e-3
g_m = (elbo_reparam(phi_m+h, phi_logs, eps) - elbo_reparam(phi_m-h, phi_logs, eps))/(2*h)
g_s = (elbo_reparam(phi_m, phi_logs+h, eps) - elbo_reparam(phi_m, phi_logs-h, eps))/(2*h)
print(f"\nELBO(φ_m=0.5, φ_s=0.8) = {E0:.4f}")
print(f"有限差分梯度（重参数化路径光滑）：∂/∂φ_m = {g_m:.4f}, ∂/∂φ_logs = {g_s:.4f}")
# 用同一批 eps、不同步长验证梯度稳定（说明路径确实可微、无噪声不可导问题）
g_s2 = (elbo_reparam(phi_m, phi_logs+2*h, eps) - elbo_reparam(phi_m, phi_logs-2*h, eps))/(4*h)
print(f"步长加倍后 ∂/∂φ_logs = {g_s2:.4f}（稳定，差 {abs(g_s-g_s2):.4f}）")

# ============ 2) 重参数化 vs 得分函数方差 ============
M, m_batch = 400, 64
phi_m0, phi_s0 = 0.5, 0.8
grads_rep, grads_score = [], []
for _ in range(M):
    e = rng.normal(size=m_batch)
    mus = phi_m0 + phi_s0 * e
    f = np.array([log_joint(u) for u in mus])
    # 重参数化估计器：E[∂f/∂μ · ∂μ/∂φ_m]，∂f/∂μ 解析，∂μ/∂φ_m=1
    dlj = -mus + (n/sigma**2)*(data.mean() - mus)
    grads_rep.append(np.mean(dlj))
    # 得分函数估计器：E[f · ∂log q/∂φ_m]，∂log q/∂φ_m = -(μ-φ_m)/φ_s²
    grads_score.append(np.mean(f * (-(mus - phi_m0)/phi_s0**2)))
var_rep, var_score = np.var(grads_rep), np.var(grads_score)
print(f"\n梯度估计器方差（{M} 次重复，batch={m_batch}）：")
print(f"  重参数化  方差 = {var_rep:.4f}")
print(f"  得分函数  方差 = {var_score:.4f}  → 重参数化仅为 {var_rep/var_score:.3f} 倍")

# ============ 3) 变分推断拟合后验（用 FD 梯度驱动）============
phi_m, phi_logs = 0.0, inv_softplus(1.0)
lr, elbo_hist = 0.002, []
for it in range(600):
    e = rng.normal(size=512)
    elbo_hist.append(elbo_reparam(phi_m, phi_logs, e))
    gm = (elbo_reparam(phi_m+h, phi_logs, e) - elbo_reparam(phi_m-h, phi_logs, e))/(2*h)
    gs = (elbo_reparam(phi_m, phi_logs+h, e) - elbo_reparam(phi_m, phi_logs-h, e))/(2*h)
    # 梯度裁剪防止数值爆炸
    gm = np.clip(gm, -50, 50); gs = np.clip(gs, -50, 50)
    phi_m += lr * gm
    phi_logs += lr * gs / 2
    # 参数钳制在合理范围
    phi_m = np.clip(phi_m, -5, 5); phi_logs = np.clip(phi_logs, -5, 3)
phi_s_fit = softplus(phi_logs)
print(f"\n变分拟合：q(μ) ≈ N({phi_m:.4f}, {phi_s_fit:.4f}²)")
print(f"真后验：   p(μ|x) = N({m_true:.4f}, {np.sqrt(s2):.4f}²)")
print(f"ELBO：{elbo_hist[0]:.2f} → {elbo_hist[-1]:.2f}")

# ============ 绘图 ============
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

axes[0].plot(elbo_hist, color='tab:blue', lw=1.5)
axes[0].set_xlabel('迭代'); axes[0].set_ylabel('ELBO')
axes[0].set_title('变分推断：ELBO 单调上升'); axes[0].grid(alpha=0.3)

xs = np.linspace(m_true-4*np.sqrt(s2), m_true+4*np.sqrt(s2), 200)
true_pdf = np.exp(-0.5*((xs-m_true)/np.sqrt(s2))**2)/(np.sqrt(s2)*np.sqrt(2*np.pi))
q_pdf = np.exp(-0.5*((xs-phi_m)/phi_s_fit)**2)/(phi_s_fit*np.sqrt(2*np.pi))
axes[1].plot(xs, true_pdf, 'b-', lw=2, label='真后验 $p(\\mu|x)$')
axes[1].plot(xs, q_pdf, 'r--', lw=2, label='变分 $q_\\phi(\\mu)$')
axes[1].set_xlabel('$\\mu$'); axes[1].set_title('变分分布逼近真后验'); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].hist(grads_rep, bins=30, alpha=0.6, color='tab:blue', label=f'重参数化 (var={var_rep:.2f})')
axes[2].hist(grads_score, bins=30, alpha=0.6, color='tab:orange', label=f'得分函数 (var={var_score:.2f})')
axes[2].set_xlabel('梯度估计值'); axes[2].set_title('重参数化显著降低梯度方差'); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_01_10_pyro_reparam.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存：{out}")
