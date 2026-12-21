# -*- coding: utf-8 -*-
"""
恒等式 det(exp(A)) = exp(Tr(A)) 的数值核验。
思路：det(exp(tA)) 满足 f'(t)=f(t)Tr(A)、f(0)=1，故 f(t)=exp(t Tr(A))。
同时核验可对角化、不可对角化（幂零 Jordan 块）、矩阵对数与不可交换性。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
rng = np.random.RandomState(11)


def expm_eig(A):
    """矩阵指数的级数定义（对任意矩阵收敛），截断到 60 项。"""
    S = np.eye(A.shape[0])
    term = np.eye(A.shape[0])
    for k in range(1, 61):
        term = term @ A / k
        S = S + term
    return np.real_if_close(S, tol=1000)


def logm_eig(B):
    w, V = np.linalg.eig(B)
    return V @ np.diag(np.log(w)) @ np.linalg.inv(V)


# ---------- 1. 随机矩阵：det(exp(A)) 与 exp(Tr(A)) ----------
n = 6
A = rng.randn(n, n)
EA = expm_eig(A)
det_EA = np.linalg.det(EA)
rhs = np.exp(np.trace(A))
rel_det = abs(det_EA - rhs) / abs(rhs)

# 用级数独立核验 exp(A)（截断到 40 项）
S = np.eye(n)
term = np.eye(n)
for k in range(1, 41):
    term = term @ A / k
    S = S + term
series_err = np.max(np.abs(S - EA)) / np.max(np.abs(EA))

# ---------- 2. 参数 t：ODE 恒等式 ----------
ts = np.linspace(0.0, 2.0, 41)
f_det = np.array([np.linalg.det(expm_eig(t * A)) for t in ts])
f_rhs = np.exp(ts * np.trace(A))
ode_rel = np.max(np.abs(f_det - f_rhs) / np.abs(f_rhs))

# f'(t)=f(t)Tr(A) 的中心差分核验（取 t=1）
h = 1e-6
f_plus = np.linalg.det(expm_eig((1 + h) * A))
f_minus = np.linalg.det(expm_eig((1 - h) * A))
deriv_num = (f_plus - f_minus) / (2 * h)
deriv_pred = f_det[np.argmin(np.abs(ts - 1.0))] * np.trace(A)
deriv_rel = abs(deriv_num - deriv_pred) / abs(deriv_pred)

# ---------- 3. 不可对角化：幂零 Jordan 块 ----------
J = np.zeros((3, 3))
J[0, 1] = 1.0
EJ = expm_eig(J)  # 幂零时 exp(I+N)=I+N
EJ_exact = np.eye(3) + J
jordan_err = np.max(np.abs(EJ - EJ_exact))
jordan_det = np.linalg.det(EJ_exact)
jordan_rhs = np.exp(np.trace(J))

# ---------- 4. det(exp(A)) = exp(Tr A) 的对数形式 ----------
B = EA
logdet_B = np.linalg.slogdet(EA)[1]
tr_log_B = np.real(np.trace(logm_eig(EA)))
log_form_err = abs(logdet_B - tr_log_B) / abs(logdet_B)

# ---------- 5. 不可交换：exp(A+B) != exp(A)exp(B) ----------
C = rng.randn(n, n)
EAC = expm_eig(A + C)
EAC_prod = expm_eig(A) @ expm_eig(C)
noncomm_rel = np.linalg.norm(EAC - EAC_prod) / np.linalg.norm(EAC)
# 可交换对照：A 与 0.7A 可交换
E_sum = expm_eig(A + 0.7 * A)
E_prod = expm_eig(A) @ expm_eig(0.7 * A)
comm_rel = np.linalg.norm(E_sum - E_prod) / np.linalg.norm(E_sum)

# exp(A)exp(-A)=I
inv_err = np.max(np.abs(expm_eig(A) @ expm_eig(-A) - np.eye(n)))

# ---------- 6. 特征值视角：det = prod exp(lambda_i) ----------
eig_EA = np.linalg.eigvals(EA)
eig_pred = np.exp(np.linalg.eigvals(A))
# 特征值只作为集合比较：对每个 exp(lambda_i) 找最近的 lambda(e^A)
eig_err = max(np.min(np.abs(eig_EA - p)) for p in eig_pred)

print("=== 随机矩阵 (n=6) ===")
print("det(exp(A)) = %.12f" % det_EA)
print("exp(Tr(A))  = %.12f" % rhs)
print("det 相对误差 = %.3e" % rel_det)
print("级数核验 exp(A) 相对误差 = %.3e" % series_err)
print()
print("=== 参数 t 上的 ODE 恒等式 ===")
print("max_t |det(exp(tA))-exp(t TrA)|/exp(t TrA) = %.3e" % ode_rel)
print("t=1 处导数: 数值 %.6f  预测 %.6f  相对误差 %.3e" %
      (deriv_num, deriv_pred, deriv_rel))
print()
print("=== 幂零 Jordan 块 ===")
print("exp(J) 与 I+J 最大偏差 = %.3e" % jordan_err)
print("det(exp(J)) = %.12f  exp(Tr J) = %.12f" % (jordan_det, jordan_rhs))
print()
print("=== 对数形式 ===")
print("log det(B) = %.12f  Tr log(B) = %.12f  相对误差 %.3e" %
      (logdet_B, tr_log_B, log_form_err))
print()
print("=== 不可交换性 ===")
print("随机 A,C: ||exp(A+C)-exp(A)exp(C)||/||exp(A+C)|| = %.6f" % noncomm_rel)
print("可交换 A,0.7A: 相对差 = %.3e" % comm_rel)
print("max|exp(A)exp(-A)-I| = %.3e" % inv_err)
print("特征值 max|lambda(exp A)-exp(lambda(A))| = %.3e" % eig_err)

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
ax.semilogy(ts, np.abs(f_det - f_rhs), "o-", ms=3)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
ax.set_xlabel("t"); ax.set_ylabel(r"$|\det(e^{tA})-e^{t\,\mathrm{Tr}A}|$")
ax.set_title(r"ODE 恒等式的数值残差"); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(np.real(eig_EA), np.imag(eig_EA), "o", ms=7, label=r"$\lambda(e^A)$")
ax.plot(np.real(eig_pred), np.imag(eig_pred), "x", ms=8, label=r"$e^{\lambda(A)}$")
ax.axhline(0, color="gray", lw=0.6); ax.axvline(0, color="gray", lw=0.6)
ax.set_xlabel("Re"); ax.set_ylabel("Im")
ax.set_title("特征值的指数映射"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(ts, f_det, "o", ms=3, label=r"$\det(e^{tA})$")
ax.plot(ts, f_rhs, "-", lw=1.8, label=r"$e^{t\,\mathrm{Tr}A}$")
ax.set_xlabel("t"); ax.set_ylabel("行列式")
ax.set_title("行列式沿矩阵指数的时间演化"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_00_04_matrix_exp_trace.png", dpi=150)
print("saved fig_00_04_matrix_exp_trace.png")
