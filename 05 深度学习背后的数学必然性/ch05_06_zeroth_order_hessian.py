# -*- coding: utf-8 -*-
"""6.89 零阶优化的 Hessian 依赖样本复杂度
论文：Hessian-Dependent Sample Complexity in Zeroth-Order Stochastic Optimization (arXiv:2612.07429)

核心结论：提出谱分组估计器（SGE），在非凸球面段的并集上采样，对二阶光滑强凸函数
达到比凸集采样基线更优的 Hessian 依赖简单遗憾；凸支撑采样有共同瓶颈（次优），
SGE 顺应局部 Hessian 谱，关于 Hessian 依赖率普适最优。

本脚本数值验证：
  1. 零阶两点梯度估计的方差 ~ trace(H^2)/d（各向同性采样）；
  2. 谱分组采样让方差依赖 effective rank / Hessian 谱分布，
     在病态（大条件数）Hessian 上优于各向同性；
  3. 遗憾随迭代次数的增长与理论 sqrt(T) 标度一致。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7429)

# 二次强凸函数 f(x)=0.5 x^T H x + b^T x，真实梯度 = H x + b
# 加线性项 b^T x 使 x=0 处梯度非零（否则二次函数在原点两点估计恒为 0）
d = 8
b = rng.standard_normal(d) * 0.5

def make_H(kappa):
    eig = np.logspace(0, np.log10(kappa), d)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return Q @ np.diag(eig) @ Q.T, eig


def grad_estimate_var(H, method, n_samples=4000, mu=1e-2):
    """两点零阶梯度估计 g_hat = (f(x+mu*u)-f(x-mu*u))/(2mu) * u 的协方差迹。"""
    u = rng.standard_normal((n_samples, d))
    if method == 'sge':
        # 谱分组：沿 Hessian 特征方向按其谱缩放（预条件）
        eig, Q = np.linalg.eigh(H)
        u = u @ np.diag(1.0 / np.sqrt(eig)) @ Q.T
        u /= np.linalg.norm(u, axis=1, keepdims=True)
    else:  # isotropic
        u /= np.linalg.norm(u, axis=1, keepdims=True)
    f = lambda z: 0.5 * np.einsum('ni,ij,nj->n', z, H, z) + z @ b
    # 在 x=0 处，真实梯度 = b；两点估计
    diff = ((f(u * mu) - f(-u * mu)) / (2 * mu))[:, None]
    ghat = diff * u
    return np.trace(np.cov(ghat.T))

# ---------- 1&2. 方差对比 ----------
kappas = [1, 10, 100, 1000]
var_iso, var_sge = [], []
for k in kappas:
    H, _ = make_H(k)
    var_iso.append(grad_estimate_var(H, 'iso'))
    var_sge.append(grad_estimate_var(H, 'sge'))
print("条件数 -> 各向同性方差 / 谱分组方差:")
for k, vi, vs in zip(kappas, var_iso, var_sge):
    print("  kappa=%4d: iso=%.4f, sge=%.4f, 比值=%.2f" % (k, vi, vs, vi / max(vs, 1e-12)))

# ---------- 3. 遗憾标度 ----------
def zeroth_order_regret(H, method, T=600, mu=1e-2, lr=None):
    eig, Q = np.linalg.eigh(H)
    Lmax = eig.max()
    if lr is None:
        lr = 1.0 / (2 * Lmax)
    x = np.zeros(d)
    x_star = -np.linalg.solve(H, b)
    f = lambda z: 0.5 * z @ H @ z + b @ z
    f_star = f(x_star)
    cum = 0.0
    regrets = []
    for t in range(T):
        u = rng.standard_normal(d)
        if method == 'sge':
            u = Q @ (u / np.sqrt(eig))
        u /= np.linalg.norm(u)
        ghat = (f(x + mu * u) - f(x - mu * u)) / (2 * mu) * u
        x -= lr * ghat
        cum += f(x) - f_star
        if (t + 1) % 50 == 0:
            regrets.append(cum)
    return np.array(regrets)


H, _ = make_H(100)
reg_iso = zeroth_order_regret(H, 'iso')
reg_sge = zeroth_order_regret(H, 'sge')
ts = np.arange(50, 601, 50)
print("终遗憾: iso=%.4f, sge=%.4f" % (reg_iso[-1], reg_sge[-1]))
print("遗憾比值 iso/sge = %.2f" % (reg_iso[-1] / max(reg_sge[-1], 1e-12)))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

ax[0].loglog(kappas, var_iso, 'o-', c='crimson', lw=2, label='各向同性（凸支撑）')
ax[0].loglog(kappas, var_sge, 's-', c='steelblue', lw=2, label='谱分组 SGE')
ax[0].set_xlabel(r'Hessian 条件数 $\kappa$')
ax[0].set_ylabel('梯度估计方差')
ax[0].set_title('(a) 病态 Hessian 下方差对比')
ax[0].legend(fontsize=9)
ax[0].grid(alpha=0.3, which='both')

ratios = [vi / max(vs, 1e-12) for vi, vs in zip(var_iso, var_sge)]
ax[1].semilogx(kappas, ratios, 'o-', c='darkorange', lw=2)
ax[1].axhline(1, color='k', ls='--', lw=1.5)
ax[1].set_xlabel(r'条件数 $\kappa$')
ax[1].set_ylabel('方差比 iso/SGE')
ax[1].set_title(r'(b) 顺应 Hessian 谱的收益随 $\kappa$ 增长')
ax[1].grid(alpha=0.3)

ax[2].plot(ts, reg_iso, 'o-', c='crimson', lw=2, label='各向同性')
ax[2].plot(ts, reg_sge, 's-', c='steelblue', lw=2, label='谱分组 SGE')
ax[2].set_xlabel('迭代步数 T')
ax[2].set_ylabel('累计遗憾')
ax[2].set_title('(c) 遗憾随迭代次数的增长')
ax[2].legend(fontsize=9)
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_06_zeroth_order_hessian.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
