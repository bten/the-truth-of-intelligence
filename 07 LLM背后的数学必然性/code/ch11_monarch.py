# -*- coding: utf-8 -*-
"""
Monarch 矩阵：计算高效的稀疏型矩阵分解

对 n=m²，Monarch 矩阵取 M = P L P R，其中 P 是 n×n 置换矩阵
（x.reshape(m,m).T.reshape(n)），L、R 是 m×m 块对角矩阵。
它只有 2m³ = 2n^1.5 个自由参数，矩阵-向量乘法 2n^1.5 次乘法，
求逆 2n²，都低于标准情形的 n²、n³。

求解 min_M ||A-M||_F 可以化为 m² 个秩-1 近似：把 A 变成四维数组
后固定 (j,k)，M[i,j,k,l] = L[j,i,k] R[k,j,l] 是一个外积。

运行：python ch11_monarch.py
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def permute(x, m):
    return x.reshape(m, m).T.reshape(m * m)


def monarch_factorize(A, m):
    """把 n=m² 阶方阵分解为 M = P L P R 的 L、R（3D 分块形式）。"""
    M = A.reshape(m, m, m, m).transpose(1, 2, 0, 3)
    U, S, Vh = np.linalg.svd(M)
    L = (U[:, :, :, 0] * np.sqrt(S[:, :, 0])[:, :, None]).transpose(0, 2, 1)
    R = (Vh[:, :, 0] * np.sqrt(S[:, :, 0])[:, :, None]).transpose(1, 0, 2)
    return L, R


def blocks_to_2d(blocks, m):
    """(m,m,m) 分块 -> n×n 块对角矩阵。"""
    n = m * m
    X = np.zeros((m, m, m, m))
    idx = np.arange(m)
    X[idx, idx] = blocks
    return X.transpose(0, 2, 1, 3).reshape(n, n)


def monarch_matvec(blocks, x, m):
    xb = x.reshape(m, m)
    return np.einsum('bij,bj->bi', blocks, xb).reshape(m * m)


def build_monarch(L, R, m):
    """按 M = P L P R 组装成稠密 n×n 矩阵。"""
    L2, R2 = blocks_to_2d(L, m), blocks_to_2d(R, m)
    PL = L2.reshape(m, m, -1).transpose(1, 0, 2).reshape(m * m, m * m)
    PR = R2.reshape(m, m, -1).transpose(1, 0, 2).reshape(m * m, m * m)
    return PL @ PR


def main():
    rng = np.random.default_rng(0)

    # 1. 恒等式与乘法一致性 (m=8, n=64)
    m = 8
    n = m * m
    A = rng.normal(size=(n, n))
    L, R = monarch_factorize(A, m)
    M = build_monarch(L, R, m)
    M4 = np.einsum('jik,kjl->ijkl', L, R)
    print(f"恒等式 M[i,j,k,l]=L[j,i,k]R[k,j,l] 与 P L P R 的最大偏差: "
          f"{np.abs(M4 - M.reshape(m, m, m, m)).max():.2e}")

    L2, R2 = blocks_to_2d(L, m), blocks_to_2d(R, m)
    x = rng.normal(size=n)
    fast = permute(monarch_matvec(L, permute(monarch_matvec(R, x, m), m), m), m)
    print(f"快速分块乘法与 M x 的最大偏差: {np.abs(fast - M @ x).max():.2e}")

    # 2. 重构误差：稠密 vs 稀疏
    U, S, Vh = np.linalg.svd(A)
    err_lr = np.linalg.norm(A - (U[:, :m] * S[:m]) @ Vh[:m]) / np.linalg.norm(A)
    err_mo = np.linalg.norm(A - M) / np.linalg.norm(A)
    print(f"稠密 A (n=64): Monarch 相对误差 {err_mo:.4f}, 秩-m SVD {err_lr:.4f}")

    mask = rng.random((n, n)) > 0.8
    As = A * mask
    Ls, Rs = monarch_factorize(As, m)
    Ms = build_monarch(Ls, Rs, m)
    Us, Ss, Vs = np.linalg.svd(As)
    err_lr_s = np.linalg.norm(As - (Us[:, :m] * Ss[:m]) @ Vs[:m]) / np.linalg.norm(As)
    err_mo_s = np.linalg.norm(As - Ms) / np.linalg.norm(As)
    print(f"稀疏 A (20% 非零): Monarch 相对误差 {err_mo_s:.4f}, 秩-m SVD {err_lr_s:.4f}")

    # 3. FLOPs
    flops_dense = n ** 2
    flops_mon = 2 * m ** 3
    print(f"矩阵-向量乘法: 稠密 {flops_dense} 次乘法 vs Monarch {flops_mon} 次，"
          f"节省 {flops_dense / flops_mon:.1f}x ≈ sqrt(n)/2")
    print(f"参数量: 稠密 {n*n} vs Monarch {2*m**3}，比值 {n*n/(2*m**3):.1f}x")
    print(f"求逆 FLOPs: 稠密 n^3={n**3} vs Monarch 2n^2={2*n*n}，比值 {n**3/(2*n*n):.1f}x")

    # 4. 实测速度（Python 调用开销在小 n 时占主导，n>=1024 才显出优势）
    ms = [4, 8, 16, 32, 64]
    nvals, ratio = [], []
    for mm in ms:
        nn2 = mm * mm
        Ad = rng.normal(size=(nn2, nn2))
        xx = rng.normal(size=nn2)
        La, Ra = monarch_factorize(Ad, mm)
        Md = rng.normal(size=(nn2, nn2))   # 稠密基线：matvec 成本只取决于 n
        reps = max(10, int(5e5 / nn2))
        r0 = time.perf_counter()
        for _ in range(reps):
            Md @ xx
        r1 = time.perf_counter()
        for _ in range(reps):
            permute(monarch_matvec(La, permute(monarch_matvec(Ra, xx, mm), mm), mm), mm)
        r2 = time.perf_counter()
        ratio.append((r1 - r0) / (r2 - r1))
        nvals.append(nn2)
        print(f"n={nn2:5d}: 稠密 {(r1-r0)/reps*1e6:8.2f} us, "
              f"Monarch {(r2-r1)/reps*1e6:7.2f} us, 加速 {ratio[-1]:5.2f}x")
    # 5. 规模扫描（误差）
    ms_err = [4, 8, 16, 32]
    e_dense, e_sparse, e_lr = [], [], []
    for mm in ms_err:
        nn = mm * mm
        Ad = rng.normal(size=(nn, nn))
        Ld, Rd = monarch_factorize(Ad, mm)
        e_dense.append(np.linalg.norm(Ad - build_monarch(Ld, Rd, mm)) / np.linalg.norm(Ad))
        Uu, Ss2, Vv = np.linalg.svd(Ad)
        e_lr.append(np.linalg.norm(Ad - (Uu[:, :mm] * Ss2[:mm]) @ Vv[:mm]) / np.linalg.norm(Ad))
        Asp = Ad * (rng.random((nn, nn)) > 0.8)
        Lsp, Rsp = monarch_factorize(Asp, mm)
        e_sparse.append(np.linalg.norm(Asp - build_monarch(Lsp, Rsp, mm)) / np.linalg.norm(Asp))
        print(f"n={nn:5d}: 稠密 Monarch {e_dense[-1]:.3f} / 秩-m {e_lr[-1]:.3f}; "
              f"稀疏 Monarch {e_sparse[-1]:.3f}")

    # 绘图
    ns = np.array(ms_err) ** 2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.plot(ns, e_dense, 'o-', label='Monarch, dense A')
    ax.plot(ns, e_lr, 's--', label='rank-m SVD, dense A')
    ax.plot(ns, e_sparse, '^-', label='Monarch, 20%-sparse A')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('n = m^2')
    ax.set_ylabel('relative Frobenius error')
    ax.set_title('Reconstruction error')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    nn = np.logspace(1, 4, 200)
    ax.loglog(nn, nn ** 2, '-', label='dense: n^2')
    ax.loglog(nn, 2 * nn ** 1.5, '--', label='Monarch: 2 n^1.5')
    ax.set_xlabel('n')
    ax.set_ylabel('multiplications per matvec')
    ax.set_title('Matvec cost')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[2]
    ax.semilogx(nvals, ratio, 'o-', color='tab:red')
    ax.axhline(1.0, color='k', ls=':', lw=1)
    ax.set_xlabel('n')
    ax.set_ylabel('dense / Monarch time')
    ax.set_title('Measured speedup (Python overhead at small n)')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_11_monarch.png', dpi=150)
    print('已保存 fig_07_11_monarch.png')


if __name__ == '__main__':
    main()
