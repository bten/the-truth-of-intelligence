"""
生成扩散模型漫谈（二十六）：基于恒等式的蒸馏（下）——SiD 的理论补全
参考：https://spaces.ac.cn/archives/10567
  - 得分恒等式 E[<f,ε_ψ*>]=E[<f,ε>] 把 L1=E||ε_φ*-ε_ψ*||² 改写成 L2。
  - 但 ψ* 依赖生成器参数 θ，直接对 L1/L2 求梯度都有偏。
  - FGM 构造 L4=2L2(sg)-L1(sg)，满足 ∇L4=∇L1，解释 λ=0.5；
    进一步用 psg[θ] 的广义 Fisher 散度解释 λ=1。
用一维高斯（去噪器解析）+ Gauss-Hermite 求积做精确验证。
运行：python ch10_sid_lower.py
"""

import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.hermite_e import hermegauss

plt.rcParams['axes.unicode_minus'] = False

ABAR, BBAR = 0.8, 0.6          # x_t = ABAR x + BBAR eps
S0 = 1.2                        # 真实数据标准差

nodes, wts = hermegauss(80)
wts = wts / np.sqrt(2 * np.pi)  # E[f(Z)] = sum wts f(nodes), Z~N(0,1)
Z0, Z1 = np.meshgrid(nodes, nodes, indexing='ij')
W = np.outer(wts, wts)


def eps_phi(x):
    """教师：真实数据的最优去噪器 E[eps|x_t]。"""
    return BBAR * x / (ABAR ** 2 * S0 ** 2 + BBAR ** 2)


def eps_psi(x, s1):
    """学生：生成分布 N(0,s1^2) 的最优去噪器。"""
    return BBAR * x / (ABAR ** 2 * s1 ** 2 + BBAR ** 2)


# ---------- 1) 得分恒等式（在真实数据的加噪分布上验证） ----------
XT_real = ABAR * S0 * Z0 + BBAR * Z1
f_test = np.tanh(3 * XT_real) + 0.5 * XT_real ** 3
lhs = float(np.sum(W * f_test * eps_phi(XT_real)))
rhs = float(np.sum(W * f_test * Z1))
print('=== 得分恒等式 E[<f,ε_φ*>] = E[<f,ε>] ===')
print(f'  lhs={lhs:.6f}, rhs={rhs:.6f}, 相对误差={abs(lhs - rhs) / abs(rhs):.2e}')

# ---------- 2) 生成器损失（在生成数据的加噪分布上，data-free） ----------
def xt_gen(theta):
    return ABAR * np.exp(theta) * Z0 + BBAR * Z1


def loss_L1(theta):
    x = xt_gen(theta)
    return float(np.sum(W * (eps_phi(x) - eps_psi(x, np.exp(theta))) ** 2))


def loss_L2(theta):
    x = xt_gen(theta)
    return float(np.sum(W * (eps_phi(x) - eps_psi(x, np.exp(theta))) * (eps_phi(x) - Z1)))


def loss_L1_sg(theta, s1_ref):
    """ψ* 参数冻结在 s1_ref，但输入 x_t 仍随 θ 变化。"""
    x = xt_gen(theta)
    return float(np.sum(W * (eps_phi(x) - eps_psi(x, s1_ref)) ** 2))


def loss_L2_sg(theta, s1_ref):
    x = xt_gen(theta)
    return float(np.sum(W * (eps_phi(x) - eps_psi(x, s1_ref)) * (eps_phi(x) - Z1)))


def loss_L4_sg(theta, s1_ref):
    return 2 * loss_L2_sg(theta, s1_ref) - loss_L1_sg(theta, s1_ref)


theta_star = np.log(S0)                  # 生成器匹配真实分布
theta_eval = theta_star + 0.4
s1_eval = np.exp(theta_eval)
print('=== L1 = L2（恒等式成立时二者相等） ===')
print(f'  θ=θ*+0.4: L1={loss_L1(theta_eval):.6f}, L2={loss_L2(theta_eval):.6f}')

eps_fd = 1e-6
grad_L1 = (loss_L1(theta_eval + eps_fd) - loss_L1(theta_eval - eps_fd)) / (2 * eps_fd)
grad_L4 = (loss_L4_sg(theta_eval + eps_fd, s1_eval)
           - loss_L4_sg(theta_eval - eps_fd, s1_eval)) / (2 * eps_fd)
grad_lam1 = ((2 * (loss_L2_sg(theta_eval + eps_fd, s1_eval) - loss_L1_sg(theta_eval + eps_fd, s1_eval))
              - 2 * (loss_L2_sg(theta_eval - eps_fd, s1_eval) - loss_L1_sg(theta_eval - eps_fd, s1_eval)))
             / (2 * eps_fd))
print('=== 梯度对比（θ=θ*+0.4） ===')
print(f'  ∇L1(full)         = {grad_L1:+.6e}')
print(f'  ∇L4 = ∇(2L2-L1)   = {grad_L4:+.6e}   (相对差 {abs(grad_L4-grad_L1)/abs(grad_L1):.2e})')
print(f'  ∇(2(L2-L1)) [λ=1] = {grad_lam1:+.6e}   (相对差 {abs(grad_lam1-grad_L1)/abs(grad_L1):.2e})')

# ---------- 3) 损失曲线与梯度曲线 ----------
ths = np.linspace(theta_star - 1.0, theta_star + 1.0, 121)
curve_L1 = np.array([loss_L1(t) for t in ths])
curve_L4 = np.array([loss_L4_sg(t, S0) for t in ths])
g_L1 = np.gradient(curve_L1, ths)
g_L4 = np.gradient(curve_L4, ths)
print(f'  损失最小值位置: argmin L1 = {ths[np.argmin(curve_L1)]:.4f} '
      f'(θ*={theta_star:.4f})')

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
axes[0].plot(ths, curve_L1, 'k-', label='$L_1=\\mathbb{E}\\|\\epsilon_\\phi^*-\\epsilon_\\psi^*\\|^2$')
axes[0].plot(ths, curve_L4, 'r--', label='$L_4=2L_2^{(sg)}-L_1^{(sg)}$')
axes[0].axvline(theta_star, color='gray', lw=0.8, ls=':')
axes[0].set_xlabel('$\\theta=\\log s_1$'); axes[0].set_ylabel('loss')
axes[0].set_title('(a) generator loss landscape')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

axes[1].plot(ths, g_L1, 'k-', lw=2, label='$\\nabla_\\theta L_1$ (full)')
axes[1].plot(ths, g_L4, 'r--', lw=1.4, label='$\\nabla_\\theta L_4$')
axes[1].axhline(0, color='gray', lw=0.6)
axes[1].set_xlabel('$\\theta=\\log s_1$'); axes[1].set_ylabel('gradient')
axes[1].set_title('(b) gradient identity behind $\\lambda=0.5$')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_10_sid_lower.png', dpi=150)
plt.close()
print('图片已保存: fig_05_10_sid_lower.png')
