# -*- coding: utf-8 -*-
"""
门控注意力单元（GAU）还需要 Warmup 吗？

参考：苏剑林《门控注意力单元（GAU）还需要Warmup吗？》
      https://spaces.ac.cn/archives/8990

GAU 运算：
    U = phi(X Wu),  V = phi(X Wv),  Z = phi(X Wz),
    A = relu^2(Z Z^T) / (n s),  O = (U ⊙ (A V)) Wo
其中 X in R^{n x d}，Wu,Wv in R^{d x e}，Wz in R^{d x s}，Wo in R^{e x d}，phi 为 Swish。

量级估计（LeCun 初始化、X 标准正态）：
    mu  = E[phi(eps)]    = 0.2066...
    nu^2= E[phi(eps)^2]  = 0.3557...
    A_ii ~ s nu^4 / n,  A_ij ~ s mu^4 / n  =>  A_ii/A_ij ~ nu^4/mu^4 ~ 69（近似单位阵）
    E[O^2] ~ s^2 nu^12 / n^2            =>  O = O(s nu^6 / n)
s=128, n=512 时 s nu^6/n ~ 0.01，即 GAU 初始输出比输入小两个数量级，于是
    x_{l+1} = LN(x_l + GAU(x_l)) ≈ x_l
即"初始就是恒等函数"，因此不需要 Warmup。
尺度律：所有 W 同乘 lambda 时（以正齐次的 ReLU 为例）
    A -> lambda^4 A,  U,V -> lambda U, lambda V,  Wo -> lambda Wo  =>  GAU -> lambda^7 GAU.

运行：python ch06_gau_scale_no_warmup.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

D_IN, N_SEQ, S_HEAD, E_EXP = 768, 512, 128, 1536


def swish(x):
    return x / (1.0 + np.exp(-x))


def relu(x):
    return np.maximum(x, 0.0)


def moments(phi, n=240):
    """用高斯-埃尔米特求积计算 E[phi(eps)] 与 E[phi(eps)^2]。"""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / np.sqrt(2 * np.pi)
    return float(np.sum(w * phi(x))), float(np.sum(w * phi(x) ** 2))


def gau(X, W, phi, n, s, e):
    """返回 ||GAU(X)||_F / ||X||_F。W 是所有参数矩阵的列表 [Wu, Wv, Wz, Wo]。"""
    Wu, Wv, Wz, Wo = W
    U = phi(X @ Wu)
    V = phi(X @ Wv)
    Z = phi(X @ Wz)
    QK = Z @ Z.T
    A = np.maximum(QK, 0) ** 2 / (n * s)          # relu^2 / (n s)
    O = (U * (A @ V)) @ Wo
    return float(np.linalg.norm(O) / np.linalg.norm(X))


def make_W(lam=1.0, seed=0):
    rng = np.random.default_rng(seed)
    Wu = lam * rng.normal(0, np.sqrt(1 / D_IN), size=(D_IN, E_EXP))
    Wv = lam * rng.normal(0, np.sqrt(1 / D_IN), size=(D_IN, E_EXP))
    Wz = lam * rng.normal(0, np.sqrt(1 / D_IN), size=(D_IN, S_HEAD))
    Wo = lam * rng.normal(0, np.sqrt(1 / E_EXP), size=(E_EXP, D_IN))
    return [Wu, Wv, Wz, Wo]


def main():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N_SEQ, D_IN))

    mu, nu2 = moments(swish)
    nu = np.sqrt(nu2)
    print(f'[基本积分] Swish: mu = {mu:.4f}（原文 0.2066），nu^2 = {nu2:.4f}（原文 0.3557），nu = {nu:.4f}')
    print(f'[注意力] 对角/非对角之比 nu^4/mu^4 = {(nu2/mu**2)**2:.1f}（原文 ~69）')

    pred = S_HEAD * nu ** 6 / N_SEQ
    r_sw = gau(X, make_W(1.0), swish, N_SEQ, S_HEAD, E_EXP)
    r_rl = gau(X, make_W(1.0), relu, N_SEQ, S_HEAD, E_EXP)
    print(f'[输出量级] Swish: 实测 ||O||/||X|| = {r_sw:.4f}，'
          f'若把 A 近似为对角阵则理论 s*nu^6/n = {pred:.4f}')
    print(f'           ReLU: 实测 ||O||/||X|| = {r_rl:.4f}（ReLU 正齐次，只用于核验 λ^7）')

    # A 的对角/非对角结构与谱：对角元虽是非对角元的几十倍，但非对角元个数是 n-1
    Z = swish(X @ make_W(1.0)[2])
    A = np.maximum(Z @ Z.T, 0) ** 2 / (N_SEQ * S_HEAD)
    diag_mean = np.diag(A).mean()
    off_mask = ~np.eye(N_SEQ, dtype=bool)
    off_mean = A[off_mask].mean()
    print(f'[A 的结构] 对角元均值 {diag_mean:.4f}（理论 s*nu^4/n = {S_HEAD * nu2 ** 2 / N_SEQ:.4f}），'
          f'非对角元均值 {off_mean:.2e}，比值 {diag_mean / off_mean:.1f}'
          f'（理论上界 nu^4/mu^4 = {(nu2 / mu ** 2) ** 2:.1f}）')
    print(f'           谱范数 {np.linalg.norm(A, 2):.4f} ≫ 对角元：A 并非"(s nu^4/n)I"，'
          f'非对角项的累积让实际输出比对角的粗略估计大 {r_sw / pred:.1f} 倍')

    # ---- lambda^7 尺度律 ----
    lams = np.array([0.25, 0.5, 0.75, 1.0])
    r_relu = np.array([gau(X, make_W(l, 1), relu, N_SEQ, S_HEAD, E_EXP) for l in lams])
    r_swish = np.array([gau(X, make_W(l, 1), swish, N_SEQ, S_HEAD, E_EXP) for l in lams])
    ratio_relu = r_relu / r_relu[-1]
    print(f'[尺度律] ReLU 下 lambda=0.5 的输出比 {ratio_relu[1]:.6f}（理论 0.5^7 = {0.5**7:.6f}），'
          f'lambda=0.25 时 {ratio_relu[0]:.6f}（理论 {0.25**7:.6f}）')
    print(f'         Swish 下 lambda=0.5 的输出比 {r_swish[1]/r_swish[-1]:.6f}（近似 lambda^7）')
    lam002 = 0.02 / (1 / np.sqrt(D_IN))
    print(f'[结论] 0.02 标准差约为 LeCun 的 lambda={lam002:.2f}，'
          f'再叠加 lambda^7 后输出量级 {(lam002)**7:.4f}')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    ls = np.logspace(-1, 0, 13)
    rr = np.array([gau(X, make_W(l, 3), relu, N_SEQ, S_HEAD, E_EXP) for l in ls]) / r_relu[-1]
    rs = np.array([gau(X, make_W(l, 3), swish, N_SEQ, S_HEAD, E_EXP) for l in ls]) / r_swish[-1]
    ax.loglog(ls, ls ** 7, 'k--', lw=1.2, label=r'$\lambda^7$')
    ax.loglog(ls, rr, 'o-', ms=4, color='steelblue', label='ReLU（正齐次，严格 $\\lambda^7$）')
    ax.loglog(ls, rs, 's-', ms=4, color='darkorange', label='Swish（非正齐次，比 $\\lambda^7$ 更小）')
    ax.set_xlabel(r'初始化缩放倍数 $\lambda$')
    ax.set_ylabel('GAU 输出相对量级')
    ax.set_xticks([0.1, 0.2, 0.5, 1.0])
    ax.set_xticklabels(['0.1', '0.2', '0.5', '1'])
    ax.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(['1e-7', '1e-6', '1e-5', '1e-4', '1e-3', '1e-2', '1e-1', '1'])
    ax.set_title(r'所有 W 同乘 $\lambda$：GAU 输出按 7 次方收缩')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    W = make_W(1.0)
    Z = swish(X @ W[2])
    A = np.maximum(Z @ Z.T, 0) ** 2 / (N_SEQ * S_HEAD)
    diag = np.diag(A)
    off = A[~np.eye(A.shape[0], dtype=bool)]
    ax.hist(off, bins=80, alpha=0.65, color='steelblue', log=True, label='非对角 $A_{ij}$')
    ax.hist(diag, bins=80, alpha=0.65, color='crimson', log=True, label='对角 $A_{ii}$')
    ax.axvline(diag.mean(), color='crimson', ls='--', lw=1)
    ax.axvline(off.mean(), color='steelblue', ls='--', lw=1)
    ax.set_xlabel('注意力矩阵元素取值')
    ax.set_ylabel('计数（对数）')
    ax.set_title(r'初始阶段 $A\approx\frac{s\nu^4}{n}I$：对角比非对角大 $%.0f$ 倍' % (diag.mean() / off.mean()))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('fig_05_06_gau_scale_no_warmup.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_gau_scale_no_warmup.png')


if __name__ == '__main__':
    main()
