"""
生成扩散模型漫谈（二十五）：基于恒等式的蒸馏（上）——SiD
参考：https://spaces.ac.cn/archives/10085
  - 初级形式：学生数据训一个去噪器 eps_psi*，再令 eps_psi* 逼近教师 eps_phi*：
        L1 = E||eps_phi* - eps_psi*||^2                      （交替训练，像 GAN）
  - 恒等变换（得分匹配 + 贝叶斯）：把出现两次的 eps_psi* 消掉一次，
        L2 = E<eps_phi* - eps_psi*, eps_phi* - eps>，
    数值上与 L1 相等，但对 eps_psi* 的依赖从二次降为一次。
用一维高斯（去噪器解析）与二维 Gauss-Hermite 求积做精确验证。
运行：python ch10_identity_distill_upper.py
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.hermite_e import hermegauss

plt.rcParams['axes.unicode_minus'] = False

ABAR, BBAR = 0.8, 0.6        # x_t = ABAR x0 + BBAR eps
MU_D, SD_D = 0.3, 1.0        # 教师数据分布 N(MU_D, SD_D^2)

nodes, wts = hermegauss(60)
wts = wts / np.sqrt(2 * np.pi)
Z0, Z1 = np.meshgrid(nodes, nodes, indexing='ij')
W = np.outer(wts, wts)


def eps_phi(x):
    return BBAR * (x - ABAR * MU_D) / (ABAR ** 2 * SD_D ** 2 + BBAR ** 2)


def eps_psi(x, mu, s):
    return BBAR * (x - ABAR * mu) / (ABAR ** 2 * s ** 2 + BBAR ** 2)


def losses(mu, log_s):
    """在生成分布加噪后的样本上计算 L1 与 L2（可解析，也用求积复核）。"""
    s = np.exp(log_s)
    x = ABAR * (mu + s * Z0) + BBAR * Z1
    ep, es = eps_phi(x), eps_psi(x, mu, s)
    L1 = float(np.sum(W * (ep - es) ** 2))
    L2 = float(np.sum(W * (ep - es) * (ep - Z1)))
    return L1, L2, s


# ---------- 1) L1 = L2：恒等变换不改变损失值 ----------
print('=== 1) 恒等变换：L1 与 L2 在任意 θ 上相等 ===')
print('   (mu, log s)        L1          L2        相对差')
for mu, ls in [(0.3, 0.0), (0.7, 0.26), (-0.2, -0.18)]:
    L1, L2, _ = losses(mu, ls)
    print(f'  ({mu:+.2f},{ls:+.2f})   {L1:.2e}  {L2:.2e}   '
          f'{abs(L1-L2)/max(abs(L1), 1e-30):.1e}')

# ---------- 2) 分解式：L1 = E(eps_phi-eps)^2 + E eps_psi^2 - d ----------
print('=== 2) 另一种恒等写法：L1 = E||eps_phi-eps||^2 + E||eps_psi||^2 - d ===')
mu, log_s = 0.7, 0.26
s = np.exp(log_s)
x = ABAR * (mu + s * Z0) + BBAR * Z1
ep, es = eps_phi(x), eps_psi(x, mu, s)
lhs = float(np.sum(W * (ep - es) ** 2))
rhs = float(np.sum(W * (ep - Z1) ** 2)) + float(np.sum(W * es ** 2)) - 1.0
print(f'  L1={lhs:.8f}, 右侧={rhs:.8f}, 相对差={abs(lhs-rhs)/lhs:.1e}')

# ---------- 3) 对 eps_psi* 的敏感度：二次 -> 一次 ----------
print('=== 3) 给 eps_psi* 加扰动 delta*h，L1 的变化是 L2 的两倍 ===')
mu, log_s = 0.7, 0.26
s = np.exp(log_s)
x = ABAR * (mu + s * Z0) + BBAR * Z1
ep, es = eps_phi(x), eps_psi(x, mu, s)
h = x                                   # 任意只依赖 x_t 的函数
r = ep - es
d1 = -2 * float(np.sum(W * h * r))
d2 = -float(np.sum(W * h * (ep - Z1)))
print(f'  dL1/ddelta = {d1:+.6f}, dL2/ddelta = {d2:+.6f}, 比值 = {d1/d2:.6f}')

# ---------- 4) 两种损失下降到的解是同一个 ----------
def grad(mu, log_s, kind, eps=1e-6):
    if kind == 'L1':
        f = lambda a, b: losses(a, b)[0]
    else:
        f = lambda a, b: losses(a, b)[1]
    gm = (f(mu + eps, log_s) - f(mu - eps, log_s)) / (2 * eps)
    gs = (f(mu, log_s + eps) - f(mu, log_s - eps)) / (2 * eps)
    return gm, gs


print('=== 4) 用 L1 或 L2 做梯度下降，收敛到同一组参数 ===')
for kind in ['L1', 'L2']:
    mu, ls = 0.9, 0.35
    for _ in range(400):
        gm, gs = grad(mu, ls, kind)
        mu, ls = mu - 0.6 * gm, ls - 0.6 * gs
    print(f'  {kind}: theta -> (mu={mu:.6f}, log s={ls:.6f}), '
          f'与真值距离={np.hypot(mu-MU_D, ls):.2e}')

# ---------- 5) 曲线：L1 与 L2 重合；扰动下抛物线 vs 直线 ----------
mus = np.linspace(-0.3, 0.9, 61)
c1 = np.array([losses(m, np.log(1.25))[0] for m in mus])
c2 = np.array([losses(m, np.log(1.25))[1] for m in mus])

mu0, ls0 = 0.7, 0.26
s0 = np.exp(ls0)
x = ABAR * (mu0 + s0 * Z0) + BBAR * Z1
ep, es = eps_phi(x), eps_psi(x, mu0, s0)
hh = x
deltas = np.linspace(-0.4, 0.4, 41)
cur1, cur2 = [], []
for d in deltas:
    e = es + d * hh
    cur1.append(float(np.sum(W * (ep - e) ** 2)))
    cur2.append(float(np.sum(W * (ep - e) * (ep - Z1))))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
axes[0].plot(mus, c1, 'k-', lw=2, label='$L_1$')
axes[0].plot(mus, c2, 'r--', lw=1.4, label='$L_2$ (identity)')
axes[0].axvline(MU_D, color='gray', lw=0.8, ls=':')
axes[0].set_xlabel('$\\mu$ (student mean, $s$=1.25)'); axes[0].set_ylabel('loss')
axes[0].set_title('(a) two losses, one function')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

axes[1].plot(deltas, cur1, 'k-', lw=2, label='$L_1$: quadratic in $\\delta$')
axes[1].plot(deltas, cur2, 'r--', lw=1.6, label='$L_2$: linear in $\\delta$')
axes[1].set_xlabel('perturbation $\\delta$ on $\\epsilon_\\psi^*$')
axes[1].set_ylabel('loss')
axes[1].set_title('(b) why $L_2$ is more stable')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_10_identity_distill_upper.png', dpi=150)
plt.close()
print('图片已保存: fig_05_10_identity_distill_upper.png')
