# -*- coding: utf-8 -*-
"""
旋转位置编码的完备性：任意满足 R_m^T R_n = R_(n-m) 的正交解都能化成分块对角 RoPE
  - 矩阵指数解 R_n = exp(nB) 要求 B 反对称；
  - 更一般地，任意正交矩阵 O 的幂 O^n 都是解；
  - 实反对称矩阵在正交相似下化为二维旋转块之并，因此分块对角 RoPE 无一般性损失；
  - 相似变换 P 可被 Q/K 的线性层吸收（Self Attention 情形）。

参考：苏剑林《Transformer升级之路：6、旋转位置编码的完备性分析》
      https://spaces.ac.cn/archives/9403

运行：python ch08_rope_completeness.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)
d = 8

# ---------- 任意正交矩阵的幂都是解 ----------
M = rng.normal(size=(d, d))
O, _ = np.linalg.qr(M)
print("=== 正交矩阵的幂 ===")
print(f"det(O) = {np.linalg.det(O):.3f}，"
      f"||O^T O - I|| = {np.linalg.norm(O.T @ O - np.eye(d)):.2e}")
err = 0.0
for m in (0, 1, 3, 7):
    for n in (0, 2, 5, 9):
        Rm = np.linalg.matrix_power(O, m)
        Rn = np.linalg.matrix_power(O, n)
        err = max(err, np.linalg.norm(Rm.T @ Rn - np.linalg.matrix_power(O, n - m)))
print(f"max ||R_m^T R_n - R_(n-m)|| = {err:.2e}")
O2 = O.copy()
O2[:, 0] *= -1
print(f"det=-1 的版本同样成立："
      f"{np.linalg.norm(np.linalg.matrix_power(O2, 2).T @ np.linalg.matrix_power(O2, 3) - np.linalg.matrix_power(O2, 1)):.2e}")

# ---------- 反对称矩阵指数 ----------
B = rng.normal(size=(d, d))
B = (B - B.T) / 2.0
print("\n=== exp(nB) 解 ===")
print(f"||B + B^T|| = {np.linalg.norm(B + B.T):.2e}（反对称）")


def expm_skew(Bm, t):
    """iB 是 Hermitian：B = P diag(-i λ) P^H，故 exp(tB) = P diag(e^{-i t λ}) P^H。"""
    vals, vecs = np.linalg.eigh(1j * Bm)
    out = vecs @ np.diag(np.exp(-1j * t * vals)) @ vecs.conj().T
    return np.real_if_close(out).real


err2 = 0.0
for m, n in ((1, 4), (3, 8), (0, 6)):
    lhs = expm_skew(B, m).T @ expm_skew(B, n)
    rhs = expm_skew(B, n - m)
    err2 = max(err2, np.linalg.norm(lhs - rhs))
print(f"max ||exp(mB)^T exp(nB) - exp((n-m)B)|| = {err2:.2e}")

# ---------- 谱与分块对角化 ----------
vals, vecs = np.linalg.eigh(1j * B)
print("\n=== 实反对称矩阵的谱 ===")
print(f"B 的特征值 = i*lambda，实部最大绝对值 "
      f"{np.abs(np.real(1j * vals)).max():.2e}（全部为纯虚数）")
order = np.argsort(np.abs(vals))
print(f"|虚部| 排序：{np.round(np.abs(vals[order]), 4)}")
P = vecs
diag_err = np.linalg.norm(P.conj().T @ B @ P - np.diag(-1j * vals))
orth_err = np.linalg.norm(P.conj().T @ P - np.eye(d))
print(f"||P^H B P - diag(-i*lambda)|| = {diag_err:.2e}，"
      f"||P^H P - I|| = {orth_err:.2e}")

# 奇数维：必有一个零特征值
B7 = rng.normal(size=(7, 7))
B7 = (B7 - B7.T) / 2.0
v7 = np.linalg.eigvalsh(1j * B7)
print(f"\nd=7 的反对称矩阵：|虚部| = {np.round(np.sort(np.abs(v7)), 6)}")
print("奇数维必有一个不旋转的方向（零特征值）")

# ---------- 注意力分数：相似变换可吸收 ----------
q = rng.normal(size=d)
k = rng.normal(size=d)
m, n = 5, 11
score_B = q @ expm_skew(B, n - m) @ k
qp = P.conj().T @ q
kp = P.conj().T @ k
score_L = np.real(np.conj(qp) @ np.diag(np.exp(-1j * (n - m) * vals)) @ kp)
print(f"\n=== 相似变换后分数不变 ===\n"
      f"q^T exp((n-m)B) k = {score_B:.6f}，分块对角形式 = {score_L:.6f}，"
      f"差 {abs(score_B - score_L):.2e}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.scatter(np.zeros(d), vals, c="C0", s=30)
ax.axhline(0, color="k", lw=0.8)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("实部")
ax.set_ylabel("虚部")
ax.set_title("实反对称矩阵的谱全在虚轴上")

ax = axes[1]
theta_rope = 10000.0 ** (-2.0 * np.arange(d // 2) / d)
angles = np.sort(np.abs(vals))[::-1][: d // 2]
ax.semilogy(np.arange(1, d // 2 + 1), angles, "o-", label="随机反对称 B")
ax.semilogy(np.arange(1, d // 2 + 1), theta_rope, "s--", label="标准 RoPE 的 $\\theta_i$")
ax.set_xlabel("第 $i$ 个旋转块")
ax.set_ylabel("旋转角")
ax.set_title("任意 B 的旋转角可被 P 重排，形状并无限制")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_08_rope_completeness.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_rope_completeness.png")
