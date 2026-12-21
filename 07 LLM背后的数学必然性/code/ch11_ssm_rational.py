# -*- coding: utf-8 -*-
"""
SSM 的有理生成函数视角（RFT）

线性 RNN  x_{k+1}=A x_k + B u_k,  y_k=C^T x_k 的卷积核
    K_k = C^T A^k B
的生成函数是有理函数
    G(z) = C^T (I-zA)^{-1} B = (b1+b2 z+...+bd z^{d-1})/(1+a1 z+...+ad z^d)

其中 a 是 det(λI-A) 除首项外的系数，b 来自 det(λI-A+BC^T)-det(λI-A)。
于是 K 可以先在 L 次单位根上算 G，再 IDFT 得到，复杂度 O(L log L)，
与 state size d 无关。

运行：python ch11_ssm_rational.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def stable_A(d, rng):
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    lam = np.linspace(0.3, 0.85, d)
    return Q @ np.diag(lam) @ Q.T


def main():
    rng = np.random.default_rng(7)
    d, L = 6, 64
    A = stable_A(d, rng)
    B = rng.normal(size=d)
    C = rng.normal(size=d)

    # z^L=1 时 (I-zA)^{-1} 中的 z^L A^L 可以吸收进 C
    Ct = (np.eye(d) - np.linalg.matrix_power(A, L)).T @ C

    a = np.poly(A)[1:]
    b = (np.poly(A - np.outer(B, Ct)) - np.poly(A))[1:]

    # 1. 有理恒等式
    def G_direct(z):
        return Ct @ np.linalg.solve(np.eye(d) - z * A, B)

    def G_rational(z):
        num = np.polyval(b[::-1], z)          # b1 + b2 z + ... + bd z^{d-1}
        den = np.polyval(np.r_[a[::-1], 1.0], z)   # 1 + a1 z + ... + ad z^d
        return num / den

    zs = np.exp(1j * rng.uniform(0, 2 * np.pi, size=20)) * rng.uniform(0.2, 1.3, 20)
    err_g = np.abs([G_direct(z) - G_rational(z) for z in zs]).max()
    print(f"有理恒等式 max|G(z)-num/den| = {err_g:.2e}  (d={d})")

    # 2. 冲激响应：直接递推 vs DFT 相除后 IDFT
    K_direct = np.array([C @ np.linalg.matrix_power(A, k) @ B for k in range(L)])
    a_bar = np.r_[1.0, a, np.zeros(L - d - 1)]
    b_bar = np.r_[b, np.zeros(L - d)]
    K_rtf = np.fft.ifft(np.fft.fft(b_bar) / np.fft.fft(a_bar))
    err_k = np.abs(K_rtf.real - K_direct).max() / np.abs(K_direct).max()
    print(f"冲激响应 relative max|IDFT(DFT(b)/DFT(a)) - C^T A^k B| = {err_k:.2e}")
    print(f"  参数计数: 原式 A,B,C 共 {d*d + 2*d} 个，有理式 a,b 共 {2*d} 个")

    # 3. 极点 = A 特征值的倒数
    poles = np.roots(np.r_[a[::-1], 1.0])      # 分母按 z 的升幂给出
    err_p = np.abs(np.sort_complex(1.0 / poles) -
                   np.sort_complex(np.linalg.eigvals(A))).max()
    print(f"极点 1/root(1+a1 z+...+ad z^d) 与 eig(A) 的最大偏差 {err_p:.2e}")

    # 4. |a1|+...+|ad|<1 是零点在单位圆内的充分条件
    trials = 20000
    dmax = []
    for _ in range(trials):
        r = rng.random(d) * rng.random(d)
        aa = r / r.sum() * rng.random()
        dmax.append(np.abs(np.roots(np.r_[1.0, aa])).max())
    dmax = np.array(dmax)
    print(f"随机 {trials} 组满足 sum|a|<1 的系数: max|λ| 的最大值 "
          f"{dmax.max():.4f}, 均值 {dmax.mean():.4f}, 超 1 的个数 {(dmax > 1).sum()}")
    ex = np.array([0.9, 0.9])
    print(f"反例 a=[0.9,0.9]: sum|a|={np.abs(ex).sum():.1f}>1, 但 "
          f"max|λ|={np.abs(np.roots(np.r_[1.0, ex])).max():.4f}<1 "
          f"（条件充分不必要）")

    # 绘图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    w = np.linspace(0, 2 * np.pi, 600)
    ax.semilogy(w, np.abs([G_direct(np.exp(1j * x)) for x in w]), color='tab:blue')
    ax.set_xlabel('omega')
    ax.set_ylabel('|G(e^{i omega})|')
    ax.set_title('Transfer function magnitude')
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.semilogy(np.abs(K_direct) + 1e-18, 'o', ms=3, label='C^T A^k B')
    ax.semilogy(np.abs(K_rtf.real) + 1e-18, 'x', ms=5,
                label='IDFT(DFT(b)/DFT(a))')
    ax.set_xlabel('k')
    ax.set_ylabel('|K_k|')
    ax.set_title(f'Impulse response, max err={err_k:.1e}')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[2]
    ax.hist(dmax, bins=50, color='tab:green', alpha=0.8)
    ax.axvline(1.0, color='k', ls='--', label='|lambda| = 1')
    ax.set_xlabel('max |lambda| of the denominator')
    ax.set_ylabel('#samples')
    ax.set_title('sum|a|<1 implies all roots inside unit disk')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig_07_11_ssm_rational.png', dpi=150)
    print('已保存 fig_07_11_ssm_rational.png')


if __name__ == '__main__':
    main()
