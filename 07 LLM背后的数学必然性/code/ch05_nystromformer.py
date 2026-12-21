# -*- coding: utf-8 -*-
"""
Nyströmformer：把标准 Attention 拆成三个小矩阵的乘积
参考：苏剑林《Nyströmformer：基于矩阵分解的线性化Attention方案》
      https://spaces.ac.cn/archives/8180

Nyström 近似：A ≈ softmax(Q K~^T) [softmax(Q~ K~^T)]^† softmax(Q~ K^T)
其中 Q~, K~ 由自适应平均池化（Segment-Means）得到，m << n。
脚本验证：
  1) 用精确伪逆时 m = n 与标准 Attention 严格相等；
  2) 近似误差随 m 下降，且 rank(A_hat) <= m；
  3) pINV 迭代在良态矩阵上收敛，在近秩 1 的 softmax 核上却停滞；
  4) 不显式构造 n×n 矩阵时，复杂度从 O(n^2 d) 降到 O(n m d)。
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def softmax(A):
    A = A - A.max(axis=1, keepdims=True)
    e = np.exp(A)
    return e / e.sum(axis=1, keepdims=True)


def attention(Q, K, V):
    return softmax(Q @ K.T) @ V


def segment_means(A, m):
    """自适应平均池化：把 n 个向量均分成 m 段取均值"""
    n = A.shape[0]
    out = np.zeros((m, A.shape[1]))
    for j in range(m):
        lo, hi = int(round(j * n / m)), int(round((j + 1) * n / m))
        out[j] = A[lo:hi].mean(axis=0)
    return out


def p_inv(A, iters=6):
    """Chebyshev 型迭代求伪逆，V0 = A^T / (||A||_1 ||A||_inf)"""
    A = np.asarray(A, dtype=float)
    m = A.shape[0]
    V = A.T / (np.abs(A).sum(axis=0).max() * np.abs(A).sum(axis=1).max())
    I = np.eye(m)
    for _ in range(iters):
        AV = A @ V
        V = 0.25 * V @ (13 * I - AV @ (15 * I - AV @ (7 * I - AV)))
    return V


def nystrom_linear(Q, K, V, m, iters=6):
    """线性复杂度版本：绝不显式构造 n×n 矩阵"""
    Qt, Kt = segment_means(Q, m), segment_means(K, m)
    left = softmax(Q @ Kt.T)                     # n x m
    core = p_inv(softmax(Qt @ Kt.T), iters)      # m x m
    right = softmax(Qt @ K.T)                    # m x n
    return left @ (core @ (right @ V))


def nystrom_matrix(Q, K, m, iters=None):
    """显式构造注意力矩阵（只用于误差与秩的诊断）"""
    Qt, Kt = segment_means(Q, m), segment_means(K, m)
    left = softmax(Q @ Kt.T)
    core = softmax(Qt @ Kt.T)
    core_inv = np.linalg.pinv(core) if iters is None else p_inv(core, iters)
    return left @ core_inv @ softmax(Qt @ K.T)


n, d = 128, 16
Q = rng.standard_normal((n, d)) / np.sqrt(d)
K = rng.standard_normal((n, d)) / np.sqrt(d)
V = rng.standard_normal((n, d))
O_exact = attention(Q, K, V)
A_exact = softmax(Q @ K.T)

print("=== 近似误差 vs 段数 m（n=%d, d=%d）===" % (n, d))
print("  m   |  init pINV(0 步) |  pINV 6 步 | 精确伪逆 | rank(A_hat)")
ms = [8, 16, 32, 64, 128]
err0, err6, errE, ranks = [], [], [], []
for m in ms:
    O0 = nystrom_linear(Q, K, V, m, iters=0)
    O6 = nystrom_linear(Q, K, V, m, iters=6)
    A_E = nystrom_matrix(Q, K, m, iters=None)
    OE = A_E @ V
    e0 = np.linalg.norm(O0 - O_exact) / np.linalg.norm(O_exact)
    e6 = np.linalg.norm(O6 - O_exact) / np.linalg.norm(O_exact)
    eE = np.linalg.norm(OE - O_exact) / np.linalg.norm(O_exact)
    r = int(np.linalg.matrix_rank(A_E, tol=1e-10))
    err0.append(e0); err6.append(e6); errE.append(eE); ranks.append(r)
    print("  %3d |     %.3e   |  %.3e | %.3e | %3d" % (m, e0, e6, eE, r))

print("\n=== pINV 迭代（m=32）===")
A_good = None
U, _ = np.linalg.qr(rng.standard_normal((32, 32)))
Vq, _ = np.linalg.qr(rng.standard_normal((32, 32)))
s = np.linspace(0.6, 1.4, 32)               # 良态：奇异值在 1 附近
A_good = U * s @ Vq.T
V_it = A_good.T / (np.abs(A_good).sum(axis=0).max() * np.abs(A_good).sum(axis=1).max())
res_good = []
I32 = np.eye(32)
for it in range(7):
    AV = A_good @ V_it
    res_good.append(np.linalg.norm(I32 - AV))
    V_it = 0.25 * V_it @ (13 * I32 - AV @ (15 * I32 - AV @ (7 * I32 - AV)))
V_ref = np.linalg.pinv(A_good)
print("良态矩阵（奇异值 0.6~1.4）：")
print("  残差 ||I-AV_k||_F =", " ".join("%.2e" % r for r in res_good))
print("  6 步后与 np.linalg.pinv 的相对差 = %.2e"
      % (np.linalg.norm(p_inv(A_good, 6) - V_ref) / np.linalg.norm(V_ref)))

Qt32, Kt32 = segment_means(Q, 32), segment_means(K, 32)
core = softmax(Qt32 @ Kt32.T)
sv = np.linalg.svd(core, compute_uv=False)
V_c = core.T / (np.abs(core).sum(axis=0).max() * np.abs(core).sum(axis=1).max())
res_core = []
for it in range(7):
    AV = core @ V_c
    res_core.append(np.linalg.norm(I32 - AV))
    V_c = 0.25 * V_c @ (13 * I32 - AV @ (15 * I32 - AV @ (7 * I32 - AV)))
print("Attention 核 softmax(Q~K~^T)：条件数 %.2e，最小奇异值 %.2e" % (sv[0] / sv[-1], sv[-1]))
print("  残差 ||I-AV_k||_F =", " ".join("%.2e" % r for r in res_core))

# ---------------- 复杂度：实测耗时 ----------------
print("\n=== 耗时（d=32, m=64，重复 5 次取均值）===")
for nn in (1024, 2048):
    Ql = rng.standard_normal((nn, 32)) / np.sqrt(32)
    Kl = rng.standard_normal((nn, 32)) / np.sqrt(32)
    Vl = rng.standard_normal((nn, 32))
    t0 = time.perf_counter()
    for _ in range(5):
        attention(Ql, Kl, Vl)
    t_ex = (time.perf_counter() - t0) / 5
    t0 = time.perf_counter()
    for _ in range(5):
        nystrom_linear(Ql, Kl, Vl, 64)
    t_ny = (time.perf_counter() - t0) / 5
    print("  n=%4d：标准 %.1f ms；Nyström %.1f ms；加速 %.1f 倍"
          % (nn, t_ex * 1e3, t_ny * 1e3, t_ex / t_ny))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
axes[0].loglog(ms, err6, "o-", label="pINV 6 iters")
axes[0].loglog(ms, errE, "s--", label="exact pinv")
axes[0].loglog(ms, err0, "^:", color="gray", label="pINV 0 iters")
axes[0].set_xlabel("number of segments m")
axes[0].set_ylabel(r"$\|O_{\rm nys}-O_{\rm exact}\|_F/\|O_{\rm exact}\|_F$")
axes[0].set_title("exact pinv: m = n is exact; pINV is the bottleneck")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend(fontsize=8)

axes[1].semilogy(np.arange(7), res_good, "o-", color="#3a6", label="well-conditioned A")
axes[1].semilogy(np.arange(7), res_core, "s--", color="#c63", label="softmax core (near rank-1)")
axes[1].set_xlabel("iteration")
axes[1].set_ylabel(r"$\|I-AV_k\|_F$")
axes[1].set_title("pINV needs ||I-AV_0|| < 1")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_05_nystromformer.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_nystromformer.png")
