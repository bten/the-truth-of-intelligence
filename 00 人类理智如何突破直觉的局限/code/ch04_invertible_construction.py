# -*- coding: utf-8 -*-
"""
显式、总是可逆的矩阵：M = exp(x y^T)。
利用 (x y^T)^n = <x,y>^{n-1} x y^T，得到
M = I + x y^T (e^{<x,y>}-1)/<x,y>，
且 det(M)=e^{<x,y>}、M^{-1}=exp(-x y^T)。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
rng = np.random.RandomState(23)

k = 6
x = rng.randn(k)
y = rng.randn(k)
s = float(x @ y)

# ---------- 1. 级数与闭式 ----------
S = np.outer(x, y)
denom = s if abs(s) > 1e-14 else 1.0
phi = (np.exp(s) - 1.0) / denom
M_closed = np.eye(k) + S * phi

# 级数部分和
partials = []
acc = np.eye(k)
term = np.eye(k)
for n in range(1, 61):
    term = term @ S / n
    acc = acc + term
    partials.append(np.max(np.abs(acc - M_closed)))
partials = np.array(partials)

# 与第一种定义（eig 法不适用于非对称的 xy^T？可对角化，但用大 N 级数作真值）
M_ref = np.eye(k)
term = np.eye(k)
for n in range(1, 201):
    term = term @ S / n
    M_ref = M_ref + term
closed_err = np.max(np.abs(M_closed - M_ref)) / np.max(np.abs(M_ref))

# ---------- 2. 行列式与逆 ----------
det_M = np.linalg.det(M_closed)
det_pred = np.exp(s)
det_rel = abs(det_M - det_pred) / abs(det_pred)

M_inv = np.eye(k) - S * ((1.0 - np.exp(-s)) / denom)
inv_err = np.max(np.abs(M_closed @ M_inv - np.eye(k)))

# ---------- 3. 谱：k-1 个 1 与 e^{<x,y>} ----------
eigs = np.sort_complex(np.linalg.eigvals(M_closed))
eigs_pred = np.sort_complex(np.array([1.0] * (k - 1) + [np.exp(s)]))
eig_err = np.max(np.abs(eigs - eigs_pred))

# ---------- 4. 参数账本 ----------
n_params = 2 * k
n_full = k * k

# ---------- 5. 多个因子相乘：仍然可逆 ----------
x2, y2 = rng.randn(k), rng.randn(k)
x3, y3 = rng.randn(k), rng.randn(k)
def factor(xx, yy):
    ss = float(xx @ yy)
    return np.eye(k) + np.outer(xx, yy) * ((np.exp(ss) - 1.0) / (ss if abs(ss) > 1e-14 else 1.0))
P = factor(x, y) @ factor(x2, y2) @ factor(x3, y3)
det_P = np.linalg.det(P)
det_P_pred = np.exp(s + float(x2 @ y2) + float(x3 @ y3))
det_P_rel = abs(det_P - det_P_pred) / abs(det_P_pred)
cond_P = np.linalg.cond(P)

# ---------- 6. 扫描 <x,y>：条件数与 det ----------
svals = np.linspace(-3.0, 3.0, 61)
dets, conds = [], []
for val in svals:
    xx = np.array([1.0] + [0.0] * (k - 1))
    yy = np.array([val] + [0.0] * (k - 1))
    MM = factor(xx, yy)
    dets.append(np.linalg.det(MM))
    conds.append(np.linalg.cond(MM))
dets = np.array(dets)
conds = np.array(conds)

print("=== 闭式与级数 ===")
print("<x,y> = %.12f" % s)
print("闭式与 200 阶级数相对误差 = %.3e" % closed_err)
print("N=1/2/4/8/16 的逐项误差 = " + " / ".join("%.3e" % partials[i - 1] for i in (1, 2, 4, 8, 16)))
print()
print("=== 行列式与逆 ===")
print("det(M) = %.12f  e^{<x,y>} = %.12f  相对误差 %.3e" %
      (det_M, det_pred, det_rel))
print("max|M M^{-1} - I| = %.3e" % inv_err)
print()
print("=== 谱 ===")
print("max|lambda(M)-{1,...,1,e^{<x,y>}}| = %.3e" % eig_err)
print("特征值实部 = " + " ".join("%.6f" % v.real for v in eigs))
print()
print("=== 参数与多因子 ===")
print("参数量 2k = %d, 一般矩阵 k^2 = %d, 比值 = %.6f" % (n_params, n_full, n_params / n_full))
print("三因子行列式 = %.12f, 预测 %.12f, 相对误差 %.3e" %
      (det_P, det_P_pred, det_P_rel))
print("三因子条件数 = %.6f" % cond_P)
print()
print("=== 扫描 <x,y> ===")
print("min det = %.6e, max det = %.6e" % (dets.min(), dets.max()))
print("min cond = %.6f, max cond = %.6f" % (conds.min(), conds.max()))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
ax.semilogy(np.arange(1, 61), partials + 1e-300, "o-", ms=3)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
ax.set_xlabel("级数截断 N"); ax.set_ylabel(r"$\|S_N-M\|_{\max}$")
ax.set_title(r"$e^{xy^\top}$ 的级数截断误差"); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(np.real(eigs), np.imag(eigs), "o", ms=8, label=r"$\lambda(M)$")
ax.plot(np.real(eigs_pred), np.imag(eigs_pred), "x", ms=9, label=r"$\{1,\dots,1,e^{\langle x,y\rangle}\}$")
ax.axhline(0, color="gray", lw=0.6); ax.axvline(0, color="gray", lw=0.6)
ax.set_xlabel("Re"); ax.set_ylabel("Im")
ax.set_title("秩一扰动矩阵的谱"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(svals, dets, label=r"$\det M$")
ax.plot(svals, np.exp(svals), "--", label=r"$e^{\langle x,y\rangle}$")
ax.set_yscale("log")
ax.set_xlabel(r"$\langle x,y\rangle$"); ax.set_ylabel("行列式")
ax.set_title("行列式随内积指数增长"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_00_04_invertible_construction.png", dpi=150)
print("saved fig_00_04_invertible_construction.png")
