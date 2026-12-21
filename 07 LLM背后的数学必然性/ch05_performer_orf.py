# -*- coding: utf-8 -*-
"""
Performer：随机特征的无偏性、正交化与模长分层为什么能降方差
参考：苏剑林《Performer：用随机投影将Attention的复杂度线性化》
      https://spaces.ac.cn/archives/7921

核心恒等式（omega ~ N(0, I_d)）：
    exp(q.k) = E[ exp(omega.q - ||q||^2/2) * exp(omega.k - ||k||^2/2) ]
用 m 个 omega 做蒙特卡洛，得到 m 维特征：
    q~ . k~ = (1/m) sum_i exp(omega_i.q - ||q||^2/2) exp(omega_i.k - ||k||^2/2)

脚本验证：
  1) 估计量对任意 m 无偏；
  2) 若丢掉 key 侧的 exp(-||k||^2/2)，会引入 exp(||k||^2/2) 的系统偏差；
  3) 方向正交化（ORF）与模长分层降低方差；
  4) 端到端 Attention 的相对误差随 m 下降，复杂度为 O(n m d)。
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20201201)

d = 8
q = rng.standard_normal(d) * 0.45
k = rng.standard_normal(d) * 0.45
exact = math.exp(float(q @ k))


def _haar_frame(m):
    """QR 得到的正交标架；用 sign(diag(R)) 修正 LAPACK 的符号偏置"""
    G = rng.standard_normal((d, m))
    Qm, Rm = np.linalg.qr(G)
    signs = np.sign(np.diag(Rm))
    signs[signs == 0] = 1.0
    return (Qm * signs)[:, :m]


def sample_iid(m):
    return rng.standard_normal((m, d))


def sample_orf(m):
    """方向做 Gram-Schmidt（QR），模长独立从 chi_d 抽样"""
    Qm = _haar_frame(m)
    radii = np.sqrt(rng.chisquare(d, size=m))
    return Qm.T * radii[:, None]


def chi_cdf(r, dim):
    """偶数维 chi 分布的 CDF：chi_d = sqrt(chi2_d)"""
    x = 0.5 * r * r
    s = sum(x ** j / math.factorial(j) for j in range(dim // 2))
    return 1.0 - math.exp(-x) * s


def chi_ppf(p, dim):
    lo, hi = 0.0, 30.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if chi_cdf(mid, dim) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_stratified(m):
    """方向正交化 + 模长按 chi 分布的分位数分层"""
    Qm = _haar_frame(m)
    radii = np.array([chi_ppf(i / (m + 1.0), d) for i in range(1, m + 1)])
    return Qm.T * radii[:, None]


def estimate(omega, q, k, symmetric=True):
    fq = np.exp(omega @ q - 0.5 * (q @ q))
    if symmetric:
        fk = np.exp(omega @ k - 0.5 * (k @ k))
    else:
        # 只丢掉 key 侧的模长项：多出 exp(||k||^2/2) 的乘性偏差
        fk = np.exp(omega @ k)
    return float(np.mean(fq * fk))


ms = [2, 4, 8]
reps = 4000
res = {}
print("=== 标量核估计（d=%d, q.k=%.6f, exact=%.6f, %d 次重复）==="
      % (d, float(q @ k), exact, reps))
print("  m | iid 偏差 | ORF 偏差 | 分层 偏差 | iid 方差/ exact^2 | ORF/ iid | 分层/ iid")
for m in ms:
    vals_i, vals_o, vals_s = [], [], []
    for _ in range(reps):
        vals_i.append(estimate(sample_iid(m), q, k))
        vals_o.append(estimate(sample_orf(m), q, k))
        vals_s.append(estimate(sample_stratified(m), q, k))
    vals_i, vals_o, vals_s = map(np.array, (vals_i, vals_o, vals_s))
    bi = vals_i.mean() / exact - 1
    bo = vals_o.mean() / exact - 1
    bs = vals_s.mean() / exact - 1
    vi, vo, vs = vals_i.var(), vals_o.var(), vals_s.var()
    res[m] = (bi, bo, bs, vi, vo, vs)
    print("  %d | %+.2e | %+.2e | %+.2e | %.4e | %.3f | %.3f"
          % (m, bi, bo, bs, vi / exact ** 2, vo / vi, vs / vi))

# 非对称 key 特征的偏差
m = 4
bad = np.array([estimate(sample_iid(m), q, k, symmetric=False) for _ in range(reps)])
bad_bias = bad.mean() / exact - 1
bad_theory = math.exp(0.5 * float(k @ k)) - 1
print("\n丢掉 key 侧 exp(-||k||^2/2)：相对偏差 %+.4f，理论 exp(||k||^2/2)-1 = %+.4f"
      % (bad_bias, bad_theory))

# ---------------- 端到端 Attention ----------------
n = 64
Q = rng.standard_normal((n, d)) * 0.45
K = rng.standard_normal((n, d)) * 0.45
V = 1.0 + 0.5 * rng.standard_normal((n, d))


def softmax(A):
    A = A - A.max(axis=1, keepdims=True)
    E = np.exp(A)
    return E / E.sum(axis=1, keepdims=True)


O_exact = softmax(Q @ K.T) @ V
attn_reps = 300
attn = {"iid": [], "orf": [], "strat": []}
for m in ms:
    errs = {"iid": [], "orf": [], "strat": []}
    for _ in range(attn_reps):
        for name, sampler in (("iid", sample_iid), ("orf", sample_orf), ("strat", sample_stratified)):
            omega = sampler(m)
            Fq = np.exp(Q @ omega.T - 0.5 * np.sum(Q ** 2, axis=1, keepdims=True))
            Fk = np.exp(K @ omega.T - 0.5 * np.sum(K ** 2, axis=1, keepdims=True))
            S = (Fq @ Fk.T) / m          # 蒙特卡洛平均，不能省掉 1/m
            Ohat = softmax(S) @ V
            errs[name].append(np.linalg.norm(Ohat - O_exact) / np.linalg.norm(O_exact))
    for name in errs:
        attn[name].append(float(np.mean(errs[name])))

print("\n=== 端到端 Attention（n=%d, d=%d, %d 次平均）===" % (n, d, attn_reps))
print("  m | iid 相对误差 | ORF 相对误差 | 分层 相对误差")
for idx, m in enumerate(ms):
    print("  %d | %.4f | %.4f | %.4f"
          % (m, attn["iid"][idx], attn["orf"][idx], attn["strat"][idx]))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

mse_iid = [res[m][3] / exact ** 2 for m in ms]
mse_orf = [res[m][4] / exact ** 2 for m in ms]
mse_str = [res[m][5] / exact ** 2 for m in ms]
axes[0].semilogy(ms, mse_iid, "o-", label="iid Gaussian")
axes[0].semilogy(ms, mse_orf, "s-", label="orthogonal directions")
axes[0].semilogy(ms, mse_str, "^-", label="orthogonal + stratified radii")
axes[0].set_xlabel("number of random features m")
axes[0].set_ylabel(r"MSE / exact$^2$")
axes[0].set_title("ORF and radial stratification reduce variance")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend(fontsize=8)

axes[1].plot(ms, attn["iid"], "o-", label="iid Gaussian")
axes[1].plot(ms, attn["orf"], "s-", label="orthogonal directions")
axes[1].plot(ms, attn["strat"], "^-", label="orthogonal + stratified radii")
axes[1].set_xlabel("number of random features m")
axes[1].set_ylabel(r"$\|O_{\rm perf}-O_{\rm exact}\|_F/\|O_{\rm exact}\|_F$")
axes[1].set_title("end-to-end attention error")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_05_performer_orf.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_performer_orf.png")
