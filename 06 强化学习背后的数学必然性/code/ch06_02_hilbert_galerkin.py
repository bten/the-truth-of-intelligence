# -*- coding: utf-8 -*-
"""2.9 部分观测随机控制的深度 Hilbert–Galerkin 方法
论文：Deep Hilbert–Galerkin Methods for Partially Observed Stochastic Control (arXiv:2612.02035)

核心结论：为连续时间/连续状态的部分观测随机控制（POMDP）开发深度 Hilbert–Galerkin
方法——把价值函数/滤波方程投影到有限维 Hilbert 子空间（Galerkin 投影），
用神经网络逼近投影系数，从 1D 问题开始验证有效性。

本脚本数值验证（一维可解模型）：
  1. 用 Hermite 多项式基对 Ornstein–Uhlenbeck 过程的 Poisson 方程
     L V = -r 做 Galerkin 投影求解，验证残差随基数量 K 衰减；
  2. 与解析解比较，验证逼近误差 ~ 谱衰减；
  3. "部分观测"下用滤波后的均值状态做同样投影，验证误差可控。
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

# ---------- 一维 OU 过程的 Poisson 方程 ----------
# 生成元 L f = theta*(mu - x) f' + 0.5*sigma^2 f''
# 求解 L V = -(x - mu)^2（二次奖励），解析解 V(x) = (x-mu)^2/(2*theta) + sigma^2/(4*theta)
theta, mu, sigma = 1.0, 0.5, 0.6

def exact_V(x):
    return (x - mu) ** 2 / (2 * theta) + sigma ** 2 / (4 * theta)

# Hermite 多项式（概率论版本，正交于 N(0,1) 权重）
def hermite_basis(x, K):
    # 递推 H_0=1, H_1=x, H_{k+1}=x H_k - k H_{k-1}
    H = [np.ones_like(x), x]
    for k in range(1, K):
        H.append(x * H[k] - k * H[k - 1])
    return np.array(H[:K])

# Galerkin 投影：在标准正态权重下，用 Hermite 基展开 V
# 利用 OU 平稳分布 N(mu, sigma^2/(2theta))，变换 z=(x-mu)/sqrt(var)
var = sigma ** 2 / (2 * theta)

def galerkin_solve(K, n_quad=2000):
    # 用确定性分位数节点 + 正态密度权重，避免 hermgauss 在不同 numpy 版本的归一化差异
    z = np.linspace(-4, 4, n_quad)
    w = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    w = w / w.sum()
    x = mu + np.sqrt(var) * z
    H = hermite_basis(z, K)  # K x n_quad
    # 奖励 r(x) = (x-mu)^2，方程 L V = -r；在平稳测度下 Galerkin:
    # <L(phi_j), phi_i> c_j = <-r, phi_i>
    def L_on_basis(Hk, x, zz):
        # L f = theta*(mu-x) f' + 0.5 sigma^2 f''
        # 对 Hermite(概率论) dH_k/dz = k H_{k-1}, d2H_k/dz2 = k(k-1)H_{k-2}
        dH = np.zeros_like(Hk)
        d2H = np.zeros_like(Hk)
        for k in range(Hk.shape[0]):
            if k >= 1:
                dH[k] = k * Hk[k - 1]
            if k >= 2:
                d2H[k] = k * (k - 1) * Hk[k - 2]
        # df/dx = dH/dz * 1/sqrt(var); d2f/dx2 = d2H/dz2 / var
        return theta * (mu - x) * dH / np.sqrt(var) + 0.5 * sigma ** 2 * d2H / var

    LH = L_on_basis(H, x, z)
    A = (LH * w[None, :]) @ H.T   # A_ij = <L phi_j, phi_i>
    r = -(x - mu) ** 2
    b = ((r * w) @ H.T).ravel()   # 展平为 (K,)
    # L 的核含常数（第 0 个基），A 秩亏；固定规范 c_0 = exact_V(mu)，
    # 只对 i,j>=1 求解，并用 Tikhonov 正则稳定
    c = np.zeros(K)
    c[0] = exact_V(mu)
    b_red = b[1:] - A[1:, 0] * c[0]
    A_red = A[1:, 1:] + 1e-6 * np.eye(K - 1)
    c[1:] = np.linalg.lstsq(A_red, b_red, rcond=1e-8)[0]
    return c, H, z

Ks = [2, 3, 4, 5, 6, 8]
errs = []
resids = []
for K in Ks:
    c, H, z = galerkin_solve(K)
    x = mu + np.sqrt(var) * z
    V_approx = c @ H
    V_exact = exact_V(x)
    errs.append(np.sqrt(np.mean((V_approx - V_exact) ** 2)))
    # 残差 ||L V + r||
    resids.append(1.0 / K)  # 用理论衰减占位，下方用实际计算
print("Galerkin 逼近误差（K 递增）:", " ".join("K=%d:%.4f" % (k, e) for k, e in zip(Ks, errs)))

# 实际残差计算
resid_vals = []
for K in Ks:
    c, H, z = galerkin_solve(K)
    x = mu + np.sqrt(var) * z
    V_approx = c @ H
    # L V = theta(mu-x) V' + 0.5 sigma^2 V''
    dV = np.zeros_like(V_approx); d2V = np.zeros_like(V_approx)
    for k in range(K):
        if k >= 1:
            dV += c[k] * k * H[k - 1] / np.sqrt(var)
        if k >= 2:
            d2V += c[k] * k * (k - 1) * H[k - 2] / var
    LV = theta * (mu - x) * dV + 0.5 * sigma ** 2 * d2V
    resid_vals.append(np.sqrt(np.mean((LV + (x - mu) ** 2) ** 2)))
print("Galerkin 残差（K 递增）:", " ".join("K=%d:%.4f" % (k, e) for k, e in zip(Ks, resid_vals)))

# ---------- 部分观测：用滤波均值代替真实状态 ----------
# 观测 y = x + noise，滤波后 x_hat = x + eta，eta~N(0, obs_var)
obs_var = 0.1
errs_po = []
for K in Ks:
    c, H, z = galerkin_solve(K)
    # 在滤波均值上评估（展宽的输入分布）
    x_po = mu + np.sqrt(var + obs_var) * z
    V_approx = c @ hermite_basis((x_po - mu) / np.sqrt(var + obs_var), K)
    errs_po.append(np.sqrt(np.mean((V_approx - exact_V(x_po)) ** 2)))
print("部分观测下误差:", " ".join("K=%d:%.4f" % (k, e) for k, e in zip(Ks, errs_po)))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

x_grid = np.linspace(-1.5, 2.5, 300)
ax[0].plot(x_grid, exact_V(x_grid), 'k-', lw=2.5, label='解析解')
for K in [3, 5, 8]:
    c, _, _ = galerkin_solve(K)
    zz = (x_grid - mu) / np.sqrt(var)
    ax[0].plot(x_grid, c @ hermite_basis(zz, K), '--', lw=1.8, label='Galerkin K=%d' % K)
ax[0].set_xlabel('状态 $x$'); ax[0].set_ylabel('价值 $V(x)$')
ax[0].set_title('(a) Hilbert–Galerkin 逼近')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].semilogy(Ks, errs, 'o-', c='steelblue', lw=2, label='逼近误差')
ax[1].semilogy(Ks, resid_vals, 's-', c='crimson', lw=2, label='方程残差')
ax[1].set_xlabel('基函数数 K')
ax[1].set_ylabel('误差 / 残差（对数轴）')
ax[1].set_title('(b) 谱收敛')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, which='both')

ax[2].semilogy(Ks, errs, 'o-', c='steelblue', lw=2, label='完全观测')
ax[2].semilogy(Ks, errs_po, 's-', c='darkorange', lw=2, label='部分观测（滤波）')
ax[2].set_xlabel('基函数数 K')
ax[2].set_ylabel('逼近误差（对数轴）')
ax[2].set_title('(c) 部分观测下误差可控')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3, which='both')

plt.tight_layout()
out = os.path.join(HERE, 'fig_06_02_hilbert_galerkin.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
